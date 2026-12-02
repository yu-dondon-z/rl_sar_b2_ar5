"""PC4 commissioning only: no actor, B2 takeover or position commands.

Live mode DOES exchange Z1 PASSIVE. Independently support arm and tool first.
"""
import argparse
from collections import deque
import json
import socket
import sys
import threading
import time

import camera_check as camera
import cv2
import numpy as np
from dual_camera_perception import camera_geometry,quaternion_wxyz_to_matrix
from feedback import Z1MotorResponse
from native_io import library,check,snapshot
from vd12_gun_mask import NearClippedEncoderGunMask


class StationaryFeedback:
    def __init__(self):
        self.samples=deque(maxlen=1024)
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.error=None

    def collect(self,lib):
        response=Z1MotorResponse()
        try:
            while not self.stop.is_set():
                state=snapshot(lib)
                now=time.monotonic()
                if not state.z1_time or not state.b2_time:
                    self.stop.wait(.002);continue
                if state.fault or any(state.motor_fault) or any(state.z1_connected) or any(int(v)&63 for v in state.z1_error):
                    raise ValueError('hardware fault in stationary check')
                if not all(0<=now-t<.1 for t in (state.z1_time,state.b2_time)):
                    raise ValueError('stale controller feedback')
                if response.observe(state,now)['z1_motor_vector_repeated_while_moving']:
                    raise ValueError('repeated moving arm feedback')
                q=np.array(state.q)[[8,13,14,15,16,17]]
                quat=np.array(state.quaternion); dq=np.array(state.dq); gyro=np.array(state.omega)
                if not np.isfinite(np.r_[q,quat,dq,gyro]).all() or abs(np.linalg.norm(quat)-1)>.02:
                    raise ValueError('invalid stationary feedback')
                if max(abs(dq))>.12 or np.linalg.norm(gyro)>.1:
                    raise ValueError('not stationary; no geometry accepted')
                gravity=-quaternion_wxyz_to_matrix(quat)[2]
                with self.lock:
                    self.samples.append((state.z1_time,q,state.b2_time,gravity))
                self.stop.wait(.003)
        except Exception as exc:self.error=exc

    def at(self,stamp):
        if self.error:raise self.error
        with self.lock: rows=list(self.samples)
        if not rows:raise ValueError('no stationary feedback')
        a=min(rows,key=lambda row:abs(row[0]-stamp))
        b=min(rows,key=lambda row:abs(row[2]-stamp))
        if max(abs(a[0]-stamp),abs(b[2]-stamp))>.04:
            raise ValueError('no feedback within 40 ms of rear host receipt')
        return a[0],a[1],b[2],b[3]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['fixture','live'])
    parser.add_argument('--supported-passive',action='store_true')
    parser.add_argument('--pairs',type=int,default=5)
    a=parser.parse_args()
    if not 1<=a.pairs<=50:parser.error('require 1..50 pairs')
    live=a.mode=='live'
    topology=json.loads((camera.ROOT/'config/b2_pc4.json').read_text())
    if live and (socket.gethostname().split('.')[0]!=topology['runtime_host'] or not a.supported_passive):
        parser.error('live requires PC4 and locally confirmed supported arm/tool for PASSIVE exchange')
    guard=StationaryFeedback()
    mask=NearClippedEncoderGunMask(camera.ROOT/'model/robot.urdf',
        near_m=json.loads((camera.ROOT/'profile.json').read_text())['mask_clip_m'])
    original=camera.evaluate
    def evaluate(det,fm,front,rm,rear,depth,out):
        rm=rm.copy()
        if live:
            stamp,q,btime,g=guard.at(rm['capture_timestamp'])
            rm.update(arm_joint_names=mask.joint_names,arm_joint_positions_rad=q.tolist(),arm_encoder_timestamp=stamp)
        det.gun_mask=mask
        K,T=camera_geometry(rm)
        excluded,_=mask.project(rm,K,T,rear.shape[:2])
        overlay=rear.copy()
        contours,_=cv2.findContours(excluded.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,(0,150,255),2)
        if not cv2.imwrite(str(out/'rear_projected_tool.jpg'),overlay):raise OSError('cannot save projected tool')
        result=original(det,fm,front,rm,rear,depth,out)
        if live and guard.error:raise guard.error
        result.update(encoder_mask_enabled=True,projected_pixels=int(np.count_nonzero(excluded)),
                      mask_fit_verified=False,arm_timestamp=rm['arm_encoder_timestamp'],
                      arm_angles_rad=rm['arm_joint_positions_rad'],arm_clock='controller_reply' if live else 'fixture',
                      rear_capture_timestamp=rm['capture_timestamp'])
        if live:
            result.update(imu_receipt=btime,gravity_b=g.tolist())
            if result.get('ground_plane_b') is not None:
                n=np.asarray(result['ground_plane_b'])[:3]
                result['plane_to_imu_up_deg']=float(np.rad2deg(np.arccos(np.clip(n@(-g)/np.linalg.norm(n),-1.,1.))))
        return result
    lib=thread=None
    try:
        if live:
            lib=library()
            check(lib,lib.vd2_open(topology['historical_b2_dds_interface'].encode(),
                  topology['z1_sdk_controller_host'].encode(),topology['z1_sdk_controller_port'],topology['z1_sdk_client_port']))
            thread=threading.Thread(target=guard.collect,args=(lib,),daemon=True);thread.start()
            limit=time.monotonic()+4
            while not guard.samples:
                if guard.error:raise guard.error
                if time.monotonic()>limit:raise ValueError('no B2/Z1 stationary samples')
                time.sleep(.01)
        return camera.main(argv=[a.mode,'--interface',topology['historical_b2_dds_interface'],'--pairs',str(a.pairs)],
                           pair_fn=evaluate,passive_io=live)
    finally:
        guard.stop.set()
        if thread:thread.join()
        if lib:lib.vd2_close()


if __name__=='__main__':sys.exit(main())

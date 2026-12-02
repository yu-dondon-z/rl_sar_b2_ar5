"""VD22 board commissioning: offline replay or stationary shadow, no motor writer."""
from pathlib import Path
import argparse
import ctypes as ct
import hashlib
import json
import socket
import sys
import threading
import time
from collections import deque

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LIB = ROOT/'python'
RHA = LIB/'vision/rhacracknet'
sys.path[:0] = list(map(str,(LIB, LIB/'vision', RHA)))
from vd14_motion_compensation import SensorMotionHistory, LegKinematics, MotionCompensatedVisualController
from vd5_visual_control import quaternion_from_matrix
from vd1_control import build_actor_observation
from vd12_gun_mask import NearClippedEncoderGunMask
from run_vd1_dual_camera_bridge import process_pair
from run_dual_camera_bridge import result_with_capture, read_frame
from dual_camera_perception import PerceptionConfig, quaternion_wxyz_to_matrix
from vd14_visual_rear import VD14RearEvidencePerception
from vd5_mujoco_control import startup_fraction
from front_geometry import BoardVisualController,NoMotionBoardVisualController,metadata_with_imu,SOURCE


class ReceiptHistory(SensorMotionHistory):
    capture_clock_field = 'capture_timestamp'

    def pose_at(self, stamp):
        from scipy.spatial.transform import Rotation
        for i in range(len(self.samples)-1, -1, -1):
            a = self.samples[i]
            if a['time_s'] == stamp:
                return a['rotation'].copy(), a['position'].copy()
            if a['time_s'] < stamp and i+1 < len(self.samples):
                b = self.samples[i+1]
                t = (stamp-a['time_s'])/(b['time_s']-a['time_s'])
                rot = Rotation.from_matrix(a['rotation'].T@b['rotation']).as_rotvec()
                return (a['rotation']@Rotation.from_rotvec(t*rot).as_matrix(),
                        (1-t)*a['position']+t*b['position'])
        raise ValueError('camera receipt outside measured motion history')


class Pipeline:
    def __init__(self, device, *, load_actor=True):
        self.cfg = json.loads((ROOT/'profile.json').read_text())
        self.q0 = np.array(self.cfg['default_q'])
        self.actor = torch.jit.load(str(ROOT/'policy.pt'),map_location='cpu').eval() if load_actor else None
        self.arm = [self.cfg['joint_names'].index('joint%d'%i) for i in range(1,7)]
        urdf = ROOT/'model/robot.urdf'
        self.mask = NearClippedEncoderGunMask(urdf,near_m=self.cfg['mask_clip_m'])
        from tool_reference import LoadedTool
        import xml.etree.ElementTree as ET
        joints=ET.parse(urdf)
        limits=[[float(joints.find(f"./joint[@name='{name}']/limit").get(key)) for key in ('lower','upper')]
                for name in self.mask.joint_names]
        self.tool=LoadedTool(self.mask.link_pose,self.cfg['tcp_position'],self.cfg['tcp_rotation'],limits)
        from arm_preparation import ArmPreparation
        self.preparation = ArmPreparation(self.tool)
        from realtime_segmenter import RealtimeSegmenter as CrackSegmenter
        detector = CrackSegmenter(ROOT/'rhanet.pth','RHANet_dep',device,.90,input_size=(360,640))
        from cropped_thinning import install
        install()
        self.perception = VD14RearEvidencePerception(config=PerceptionConfig(mode='rhanet',rhacracknet_root=str(RHA)),
            segmenter=detector,gun_mask=self.mask,rear_centerline_mode='cross_sections',
            trailing_distance=.95,max_occlusion_extension=.05,rgb_flanks_without_depth=True)
        self.motion = ReceiptHistory(LegKinematics(urdf,self.cfg['joint_names']),partial_support=True)
        self.controller = None
        self.previous = np.zeros(18)

    def begin_arm_preparation(self, now, sensor, *, standing, clearance):
        """Consume the existing writer's feedback; never open another arm client.

        clearance takes a six-axis configuration and validates the mounted tube.
        feedback_time must be the actual Z1 reply receipt, not this call's time.
        """
        self.preparation.begin(now, np.asarray(sensor['q'])[self.arm],
                               np.asarray(sensor['qd'])[self.arm],
                               feedback_time=sensor['z1_receipt'],
                               standing=standing, clearance=clearance)

    def arm_preparation_tick(self, now, sensor, reference18, *, standing,
                             clearance, visual=None, stop=False):
        """Return a proposed 18-axis reference to the single existing writer.

        The caller retains leg support and actuator ownership. Exceptions latch
        the last arm reference; they must not trigger a PASSIVE reconnect.
        This API does not grant B2 ownership or start the tracking actor.
        """
        reference = np.asarray(reference18, dtype=float).copy()
        if reference.shape != (18,) or not np.isfinite(reference).all():
            self.preparation.stop('invalid whole-body reference')
            raise ValueError('expected finite 18-axis reference')
        reference[self.arm] = self.preparation.tick(
            now, np.asarray(sensor['q'])[self.arm], np.asarray(sensor['qd'])[self.arm],
            feedback_time=sensor['z1_receipt'], standing=standing,
            clearance=clearance, visual=visual, stop=stop)
        return reference

    def packet(self, fm, fi, rm, ri, depth, rear_to_front=None):
        if fm.get('ground_plane_source')==SOURCE:
            rear=self.perception.process_rear(rm,ri,depth)
            front=self.perception.process_front(fm,fi)
            front.update({key:fm[key] for key in ('ground_plane_source','nominal_base_height_m',
                'imu_host_receive_timestamp','imu_to_image_host_receipt_gap_s','height_quality','rear_depth_used')})
        elif rear_to_front is None:
            if fm['capture_timestamp']!=rm['capture_timestamp']:
                raise ValueError('different receipt times need measured rear-to-front transport')
            front,rear = process_pair(self.perception,fm,fi,rm,ri,depth)
        else:
            rear=self.perception.process_rear(rm,ri,depth)
            if rear.get('ground_plane_b') is None:
                front=dict(valid=False,reason='no rear depth plane')
            else:
                rotation,translation=rear_to_front
                plane=np.asarray(rear['ground_plane_b'])
                normal=rotation@plane[:3]
                front=self.perception.process_front(dict(fm,ground_plane_b=np.r_[normal,plane[3]-normal@translation],
                                                         ground_plane_source='paired_rear_depth'),fi)
        return dict(schema='b2_z1_dual_vision_v1',mode='rhanet',capture_generation=rm['capture_generation'],
                    valid=bool(front['valid'] and rear['valid']),front=result_with_capture(front,fm),
                    rear=result_with_capture(rear,rm),tool_target_mode='rear_seam_direct',visual_tcp_feedback=False)

    def infer(self, observation):
        if self.actor is None:
            raise ValueError('actor disabled in preparation/vision-only pipeline')
        with torch.inference_mode():
            act = self.actor(torch.as_tensor(observation,dtype=torch.float32).reshape(1,70)).numpy()[0]
        if act.shape!=(18,) or not np.isfinite(act).all():
            raise ValueError('invalid VD22 action')
        return act,np.clip(self.q0+.25*act,-100.,100.)

    def visual_tick(self, packet, sensor, stamp, now, *, use_motion=True):
        if self.controller is None:
            p,r = self.mask.link_pose(sensor['q'][self.arm])
            if use_motion:
                self.controller = BoardVisualController(p+r@self.cfg['tcp_position'],
                    quaternion_from_matrix(r@self.cfg['tcp_rotation']),motion_history=self.motion,speed=.2,
                    trailing_distance=.95,working_clearance_m=.008,stale_timeout_s=1.,rear_path_memory_s=.6,
                    max_occlusion_extension=.05,historical_tangent_estimate=False)
            else:
                self.controller = NoMotionBoardVisualController(p+r@self.cfg['tcp_position'],
                    quaternion_from_matrix(r@self.cfg['tcp_rotation']),speed=.2,
                    trailing_distance=.95,working_clearance_m=.045,stale_timeout_s=1.,rear_path_memory_s=0.,
                    max_occlusion_extension=.05,historical_tangent_estimate=False,
                    real_max_occlusion_extension=.28,real_rear_hold_s=.75,
                    real_max_lateral_y=.08,real_tool_slew_mps=.25)
            self.start = stamp
        result = (self.controller.update(packet,now,.02,control_time_s=stamp) if use_motion else
                  self.controller.update(packet,now,.02))
        if not result['status']['valid']:
            raise ValueError(result['status']['reason'])
        return result

    def reset_tracking_startup(self, sensor):
        if self.controller is None or not hasattr(self.controller, 'reset_startup'):
            return None
        p, r = self.mask.link_pose(sensor['q'][self.arm])
        return self.controller.reset_startup(
            p + r @ self.cfg['tcp_position'],
            quaternion_from_matrix(r @ self.cfg['tcp_rotation']))

    def shadow_tick(self, packet, sensor, stamp, now):
        result = self.visual_tick(packet, sensor, stamp, now)
        base = np.asarray(result['base_command_b'])*startup_fraction(stamp-self.start)
        obs = build_actor_observation(base,result['tool_pose_b'],sensor['gyro_b'],sensor['gravity_b'],
                                      sensor['q'],sensor['qd'],self.q0,self.previous)
        self.previous,target = self.infer(obs)
        return dict(mode='shadow_only',stamp=stamp,base_command_b=base.tolist(),tool_pose_b=result['tool_pose_b'],
                    target_rad_not_sent=target.tolist(),source_sequence=packet['rear']['sequence'])


def offline(pipe):
    data = np.load(ROOT/'golden.npz')
    errors=[]
    for ob,a,q in zip(data['observation'],data['action'],data['joint_target18_rad']):
        actual,target=pipe.infer(ob)
        np.testing.assert_allclose(actual,a,atol=1e-5,rtol=0)
        np.testing.assert_allclose(target,q,atol=1e-5,rtol=0)
        errors.append(float(np.max(np.abs(target-q))))
    fm,fi,_=read_frame(ROOT/'fixture','front',False)
    rm,ri,depth=read_frame(ROOT/'fixture','rear',True)
    # First verify the old golden exactly. Then evaluate the intentional RGB
    # evidence change separately; never overwrite the archived expected path.
    pipe.perception.rgb_flanks_without_depth=False
    pkt=pipe.packet(fm,fi,rm,ri,depth)
    ref=json.loads((ROOT/'fixture/expected.json').read_text())
    for name in ('front','rear'):
        if not pkt[name]['valid'] or pkt[name]['sequence']!=ref[name]['sequence']:
            raise ValueError('fixture did not reproduce a valid '+name+' observation')
        np.testing.assert_allclose(pkt[name]['points_b'],ref[name]['points_b'],atol=1e-4,rtol=0)
    pipe.perception.rgb_flanks_without_depth=True
    candidate=pipe.packet(fm,fi,rm,ri,depth)
    from vd5_visual_control import rear_visual_target
    old_target,old_diag=rear_visual_target(pkt['rear']['points_b'],pkt['rear']['ground_plane_b'],.95,.05)
    if not candidate['valid']:raise ValueError('candidate visual fixture invalid')
    new_target,new_diag=rear_visual_target(candidate['rear']['points_b'],candidate['rear']['ground_plane_b'],.95,.05)
    drift=float(np.linalg.norm(new_target-old_target))
    if drift>.005 or new_diag['rear_target_source']!=old_diag['rear_target_source']:
        raise ValueError('candidate changed fixture work point over 5 mm or changed provenance')
    np.testing.assert_allclose(candidate['front']['points_b'],pkt['front']['points_b'],atol=1e-4,rtol=0)
    pkt=candidate
    # Recorded clocks only: run the board control API on the capture's simulation
    # timeline. This is a replay test, not a claim about hardware receipt latency.
    samples=json.loads((ROOT/'fixture/motion.json').read_text())
    for sensor in samples:
        sensor.update(q=np.array(sensor['q']),qd=np.array(sensor['qd']))
        pipe.motion.sample(sensor['time_s'],sensor,sensor['foot_load_n'])
    for name in ('front','rear'):
        pkt[name]['capture_timestamp']=pkt[name].pop('capture_sim_time_s')
    row=pipe.shadow_tick(pkt,sensor,sensor['time_s'],sensor['time_s'])
    if not np.isfinite(row['target_rad_not_sent']).all(): raise ValueError('invalid shadow target')
    from tool_reference import BrakeLift
    arm=sensor['q'][pipe.arm]
    plane=np.array(pkt['rear']['ground_plane_b'])
    alignment=pipe.tool.align_reference(arm,sensor['qd'][pipe.arm],arm,row['tool_pose_b'],plane)
    braking=BrakeLift(pipe.tool)
    lift=braking.tick(sensor['time_s'],arm,sensor['qd'][pipe.arm],arm,sensor['gravity_b'],sensor['gyro_b'],plane)
    if np.max(abs(alignment-arm))>.00800001 or np.max(abs(lift-arm))>.02000001:
        raise ValueError('unbounded tool reference')
    try:
        braking.tick(sensor['time_s']+.1,arm,sensor['qd'][pipe.arm],lift,sensor['gravity_b'],sensor['gyro_b'],plane)
    except ValueError as err:
        if 'interrupted' not in str(err):raise
    else:raise ValueError('stale brake sample accepted')
    from replay_keys import replay
    key_review = replay(ROOT/'fixture/lifecycle.json', (
        data['observation'][0], pipe.infer,
        lambda q: np.testing.assert_allclose(q,data['joint_target18_rad'][0],atol=1e-5,rtol=0)))
    print(json.dumps(dict(mode='offline',actor_samples=len(errors),max_target_error_rad=max(errors),
                          image_pair='legacy golden exact; candidate valid with same target provenance',
                          candidate_target_shift_m=drift,tool_reference='align/lift bounds and time gap checked',
                          key_review=key_review,robot_io=False)))


def shadow(pipe,args):
    """Explicit board-only passive session. No acquire, LOWCMD or automatic launcher."""
    from cameras import (Capture,FrontDecoder,calibration,front_loop,rear_loop,paired_metadata)
    from feedback import Z1MotorResponse
    from native_io import library,check,State
    topology=json.loads((ROOT/'config/b2_pc4.json').read_text())
    if socket.gethostname().split('.')[0] != topology['runtime_host']:
        raise ValueError('shadow requires verified B2 PC4 hostname; no transport opened')
    if args.interface=='lo' or args.interface not in dict(socket.if_nameindex()).values():
        raise ValueError('B2 DDS interface missing or loopback; no transport opened')
    foot=list(map(int,args.foot_order.split(',')))
    if sorted(foot)!=list(range(4)) or not np.isfinite(args.newtons_per_count) or args.newtons_per_count<=0:
        raise ValueError('require measured FL,FR,RL,RR slot mapping and N/count calibration')
    fc=calibration(ROOT/'config/front_rgb.yaml'); rc=calibration(ROOT/'config/rear_d435i.yaml')
    stop=threading.Event(); lock=threading.Lock(); hist=deque(maxlen=1500); failures=[]
    front,rear=Capture(),Capture()
    decoder=FrontDecoder(fc)
    lib=library()
    lib.vd22_sensor_snapshot.argtypes=[ct.POINTER(State),ct.POINTER(ct.c_double)]
    check(lib,lib.vd2_open(args.interface.encode(),topology['z1_sdk_controller_host'].encode(),
                           topology['z1_sdk_controller_port'],topology['z1_sdk_client_port']))
    generation=time.time_ns(); packet=None; response=Z1MotorResponse()
    def sensors():
        last=None; deadline=time.monotonic()+5
        initialized=False; quiet_since=None
        while not stop.is_set():
            state=State(); acc=(ct.c_double*3)()
            check(lib,lib.vd22_sensor_snapshot(ct.byref(state),acc))
            now=time.monotonic()
            if not state.b2_time or not state.z1_time:
                if now>deadline: raise ValueError('B2/Z1 feedback absent')
                stop.wait(.001);continue
            if (not 0<=now-state.b2_time<.1 or not 0<=now-state.z1_time<.1 or state.fault
                or any(state.motor_fault) or any(state.z1_connected) or any(int(v)&63 for v in state.z1_error)
                or response.observe(state,now)['z1_motor_vector_repeated_while_moving']):
                raise ValueError('B2/Z1 fault, stale reply or repeated moving motor feedback')
            if last==state.b2_time:
                stop.wait(.001);continue
            last=state.b2_time
            q=np.array(state.q);qd=np.array(state.dq);gyro=np.array(state.omega);quat=np.array(state.quaternion)
            if not np.isfinite(np.r_[q,qd,gyro,quat,acc]).all() or abs(np.linalg.norm(quat)-1)>.04:
                raise ValueError('invalid proprioception')
            sensor=dict(q=q,qd=qd,gyro_b=gyro,gravity_b=-quaternion_wxyz_to_matrix(quat)[2],
                        accelerometer_b_m_s2=np.array(acc))
            loads=np.array(state.foot_force)[foot]*args.newtons_per_count
            if not initialized:
                quiet=(max(abs(qd))<.10 and np.linalg.norm(gyro)<.10 and np.count_nonzero(loads>20)>=2
                       and np.linalg.norm(sensor['accelerometer_b_m_s2']+9.81*sensor['gravity_b'])<1.)
                quiet_since=(last if quiet_since is None else quiet_since) if quiet else None
                if quiet_since is None or last-quiet_since<.5: continue
                initialized=True
            with lock:
                pipe.motion.sample(last,sensor,loads)
                hist.append((state.z1_time,q[pipe.arm].copy(),last,sensor))
    def images():
        nonlocal packet
        sequence=0; last=(-1,-1)
        while not stop.is_set():
            f,_=front.get();r,_=rear.get()
            if f is None or r is None or f['number']<=last[0] or r['number']<=last[1] or abs(f['received']-r['received'])>.04:
                stop.wait(.003);continue
            with lock:
                if not hist or hist[-1][2]<max(f['received'],r['received']):
                    continue
                arm_time,arm,_,_=min(hist,key=lambda x:abs(x[0]-r['received']))
                rr,pr=pipe.motion.pose_at(r['received'])
                rf,pf=pipe.motion.pose_at(f['received'])
                relative=(rf.T@rr,rf.T@(pr-pf))
                preceding=[h for h in hist if h[2]<=f['received']]
                if not preceding:continue
                front_imu=max(preceding,key=lambda h:h[2])
            fm,rm=paired_metadata(f,r,fc,rc,generation,sequence,time.monotonic())
            fm=metadata_with_imu(fm,front_imu[3]['gravity_b'],front_imu[2],
                                 pipe.cfg['front_nominal_base_height_m'])
            if abs(arm_time-r['received'])>.04: raise ValueError('no close Z1 encoder reply for rear capture')
            rm.update(arm_joint_names=pipe.mask.joint_names,arm_encoder_timestamp=arm_time,
                      arm_joint_positions_rad=arm.tolist(),arm_timestamp_basis='controller_reply_not_motor_sample')
            new=pipe.packet(fm,decoder.decode(f)['image'],rm,r['image'],r['depth'],relative)
            with lock:packet=new
            sequence+=1;last=f['number'],r['number']
    def guarded(fn,*a):
        try: fn(*a)
        except Exception as exc: failures.append(exc); stop.set()
    threads=[]
    try:
        for fn,arguments in ((front_loop,(front,stop,args.interface,fc)),(rear_loop,(rear,stop,rc)),
                             (sensors,()),(images,())):
            t=threading.Thread(target=guarded,args=(fn,*arguments),daemon=True);threads.append(t);t.start()
        deadline=time.monotonic()+30
        while not stop.is_set():
            start=time.monotonic()
            with lock:
                if packet is not None and hist:
                    if start-hist[-1][2]>.03:raise ValueError('stale proprioception at inference')
                    if not packet['valid'] and pipe.controller is None:
                        if start>deadline:raise ValueError('no valid initial paired geometry')
                    else:
                        row=pipe.shadow_tick(packet,hist[-1][3],hist[-1][2],start)
                        print(json.dumps(row,allow_nan=False),flush=True)
                elif start>deadline:raise ValueError('stationary initialization or cameras unavailable')
            stop.wait(max(0.,.02-(time.monotonic()-start)))
        if failures:raise RuntimeError(str(failures[0]))
    finally:
        stop.set()
        for t in threads:t.join(2)
        lib.vd2_close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('offline','shadow'))
    p.add_argument('--device',default='auto')
    p.add_argument('--interface')
    p.add_argument('--foot-order',help='physically verified SDK slots for FL,FR,RL,RR')
    p.add_argument('--newtons-per-count',type=float)
    a=p.parse_args()
    if a.mode=='shadow' and not (a.interface and a.foot_order and a.newtons_per_count):
        p.error('shadow requires interface and verified foot mapping/scale')
    for name,expected in json.loads((ROOT/'sha256.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('bundle checksum mismatch: '+name)
    torch.set_num_threads(1)
    pipeline=Pipeline(a.device)
    if a.mode=='offline':offline(pipeline)
    else:shadow(pipeline,a)

"""Saved standing RGB-D/IMU review and tilt-only candidate; no hardware access."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','capture','imu','output'):ap.add_argument(name,type=Path)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.bundle.resolve()))
    import camera_check as c
    from front_geometry import metadata_with_imu
    from vd5_visual_control import front_visual_command
    from vd12_visual_control import supported_front_geometry
    c.torch.set_num_threads(1)
    samples=[json.loads(s) for s in a.imu.read_text().splitlines()]
    times=np.array([s['receipt'] for s in samples])
    if np.any(np.diff(times)<=0):raise ValueError('unordered IMU receipts')
    def imu(stamp):
        i=np.searchsorted(times,stamp,side='right')-1
        if i<0 or not 0<=stamp-times[i]<=.04:raise ValueError('no preceding IMU within 40ms')
        s=samples[i]
        if s['gyro_norm']>.1:raise ValueError('robot not stationary')
        return np.array(s['gravity_b']),float(times[i])
    det=c.VD14RearEvidencePerception(config=c.PerceptionConfig(mode='rhanet',rhacracknet_root=str(c.RHA)),
        segmenter=c.CrackSegmenter(c.ROOT/'rhanet.pth','RHANet_dep','cpu',.90,input_size=(360,640)),
        gun_mask=None,rear_centerline_mode='cross_sections',trailing_distance=.95,max_occlusion_extension=.05,
        rgb_flanks_without_depth=True)
    rows=json.loads((a.capture/'summary.json').read_text())['results']
    if len(rows)<8:raise ValueError('need at least eight pairs')
    rotations=[];matched=[]
    for i,row in enumerate(rows):
        folder=a.capture/str(i);rm=json.loads((folder/'rear_metadata.json').read_text())
        g,t=imu(rm['capture_timestamp']);up=-g/np.linalg.norm(g)
        n=np.array(row['ground_plane_b'][:3]);n/=np.linalg.norm(n)
        v=np.cross(n,up);angle=np.arccos(np.clip(n@up,-1,1))
        rotations.append(Rotation.from_rotvec(v/max(np.linalg.norm(v),1e-12)*angle))
        matched.append(dict(frame=i,gravity_b=g.tolist(),imu_receipt=t,
            rear_receipt=rm['capture_timestamp'],receipt_gap_ms=1000*(rm['capture_timestamp']-t),
            plane_to_gravity_deg=float(np.rad2deg(angle))))
    correction=Rotation.from_matrix(np.array([r.as_matrix() for r in rotations[:4]])).mean()
    T=np.array(rm['T_base_camera']);T[:3,:3]=correction.as_matrix()@T[:3,:3]
    cfg=yaml.safe_load((a.bundle/'config/rear_d435i.yaml').read_text())
    cfg.update(T_base_camera=T.tolist(),calibrated=False,
        calibration_quality='stationary_flat_floor_IMU_tilt_only_candidate',
        unresolved='translation and yaw retained from historical estimate; not installed')
    (a.output/'rear_tilt_candidate.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    out=[]
    for i,row in enumerate(rows):
        folder=a.capture/str(i)
        fm=json.loads((folder/'front_metadata.json').read_text());rm=json.loads((folder/'rear_metadata.json').read_text())
        fi=cv2.imread(str(folder/'front_rgb.png'));ri=cv2.imread(str(folder/'rear_rgb.png'));depth=np.load(folder/'depth_m.npy')
        g,t=imu(fm['capture_timestamp']);fm=metadata_with_imu(fm,g,t,.55)
        f=det.process_front(fm,fi);command=None
        if f['valid']:
            try:command=front_visual_command(f['points_b'],f['ground_plane_b'],.2,geometry_fn=supported_front_geometry)[0].tolist()
            except ValueError as exc:f['reason']=str(exc)
        variants={}
        for name,tf in [('installed',rm['T_base_camera']),('tilt_candidate',T.tolist())]:
            r=det.process_rear(dict(rm,T_base_camera=tf,depth_unit_m=1.),ri,depth)
            target=None;source=None
            if r['valid']:
                try:
                    p,d=c.rear_visual_target(r['points_b'],r['ground_plane_b'],.95,.05);target=p.tolist();source=d['rear_target_source']
                except ValueError as exc:r['reason']=str(exc)
            n=np.array(r['ground_plane_b'][:3]);up=-np.array(matched[i]['gravity_b'])
            residual=float(np.rad2deg(np.arccos(np.clip(n@up/(np.linalg.norm(n)*np.linalg.norm(up)),-1.,1.))))
            variants[name]=dict(target=target,source=source,reason=r['reason'],plane=r['ground_plane_b'],
                                plane_to_gravity_deg=residual)
            cv2.imwrite(str(a.output/f'{i}_rear_{name}.jpg'),c.overlay_frame(ri,r,name))
        cv2.imwrite(str(a.output/f'{i}_front.jpg'),c.overlay_frame(fi,f,'front IMU nominal height'))
        out.append(dict(**matched[i],front_command=command,front_reason=f['reason'],rear=variants))
    result=dict(results=out,fit_frames=list(range(4)),heldout_frames=list(range(4,len(rows))),
        correction_degrees=float(np.rad2deg(correction.magnitude())),robot_io=False,
        candidate_installed=False,assumption='observed ground is locally horizontal; IMU is in B2 base convention')
    (a.output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(dict(pairs=len(rows),correction_degrees=result['correction_degrees'],
        front_valid=sum(r['front_command'] is not None for r in out),
        rear_installed_valid=sum(r['rear']['installed']['target'] is not None for r in out),
        rear_candidate_valid=sum(r['rear']['tilt_candidate']['target'] is not None for r in out),
        heldout_residual_deg=[r['rear']['tilt_candidate']['plane_to_gravity_deg'] for r in out[4:]])))


if __name__=='__main__':main()

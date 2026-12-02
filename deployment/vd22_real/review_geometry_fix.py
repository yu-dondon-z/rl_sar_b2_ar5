"""Fit a planar tilt candidate and replay saved field data; never install calibration."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path);p.add_argument('capture',type=Path)
    p.add_argument('intrinsics',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.bundle.resolve()))
    import camera_check as c
    # Source candidate overrides only the versioned perception class.
    repo=Path(__file__).resolve().parents[2]
    import importlib.util
    spec=importlib.util.spec_from_file_location('candidate_rear',repo/'scripts/vd14_visual_rear.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from dual_camera_perception import camera_geometry
    from vd5_visual_control import front_visual_command
    from vd12_visual_control import supported_front_geometry
    rows=json.loads((a.capture/'summary.json').read_text())['results']
    rc=yaml.safe_load((a.bundle/'config/rear_d435i.yaml').read_text())
    fc=yaml.safe_load((a.bundle/'config/front_rgb.yaml').read_text())
    ik=json.loads(a.intrinsics.read_text())
    if any(r['rear_serial']!=ik['serial'] for r in rows):raise ValueError('camera serial mismatch')
    T=np.array(rc['T_base_camera']);normals=np.array([r['ground_plane_b'][:3] for r in rows])
    # The first frame estimates two tilt DOFs; remaining frames test consistency.
    normal=normals[0]/np.linalg.norm(normals[0]);up=np.array([0.,0.,1.])
    axis=np.cross(normal,up);angle=np.arccos(np.clip(normal@up,-1.,1.))
    rot=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1e-12)*angle).as_matrix()
    T[:3,:3]=rot@T[:3,:3]
    rc.update(T_base_camera=T.tolist(),calibrated=False,
              calibration_quality='candidate_flat_floor_assumed_level_base',
              unresolved='yaw, translation and simultaneous IMU alignment; not for live installation')
    (a.out/'rear_candidate.yaml').write_text(yaml.safe_dump(rc,sort_keys=False))
    f=fc['intrinsics'];kf=[[f['fx'],0,f['cx']],[0,f['fy'],f['cy']],[0,0,1]]
    c.torch.set_num_threads(1)
    det=module.VD14RearEvidencePerception(config=c.PerceptionConfig(mode='rhanet',rhacracknet_root=str(c.RHA)),
        segmenter=c.CrackSegmenter(c.ROOT/'rhanet.pth','RHANet_dep','cpu',.90,input_size=(360,640)),
        gun_mask=None,rear_centerline_mode='cross_sections',trailing_distance=.95,
        max_occlusion_extension=.05,rgb_flanks_without_depth=True)
    results=[]
    def evaluate(rm,im,depth):
        r=det.process_rear(rm,im,depth);target=None;source=None
        if r['valid']:
            try:
                xyz,diag=c.rear_visual_target(r['points_b'],r['ground_plane_b'],.95,.05)
                target=xyz.tolist();source=diag['rear_target_source']
            except ValueError as exc:r['reason']=str(exc)
        return r,dict(target=target,source=source,reason=r['reason'])
    for n,row in enumerate(rows):
        folder=a.capture/str(n);im=cv2.imread(str(folder/'rear.jpg'));depth=np.load(folder/'depth_m.npy')
        rm=dict(intrinsic_matrix=ik['intrinsic_matrix'],T_base_camera=T,depth_unit_m=1.,
                capture_timestamp=row['rear_receipt'])
        rear,target=evaluate(rm,im,depth)
        front=det.process_front(dict(intrinsic_matrix=kf,T_base_camera=fc['T_base_camera'],
            ground_plane_b=rear['ground_plane_b']),cv2.imread(str(folder/'front.jpg')))
        command=None
        if front['valid']:
            try:command=front_visual_command(front['points_b'],front['ground_plane_b'],.2,
                                             geometry_fn=supported_front_geometry)[0].tolist()
            except ValueError as exc:front['reason']=str(exc)
        cases={}
        if target['target'] is not None:
            K,M=camera_geometry(rm);pc=M[:3,:3].T@(np.array(target['target'])-M[:3,3])
            uv=(K@pc)[:2]/pc[2];y,x=np.indices(depth.shape)
            for name,hidden in [('workpoint_hidden',(abs(x-uv[0])<42)&(abs(y-uv[1])<45)),
                                ('line_hidden',abs(x-(302+.095*y))<42)]:
                image=im.copy();d=depth.copy();image[hidden]=(105,107,110);d[hidden]=np.nan
                rr,out=evaluate(rm,image,d);cases[name]=out
                cv2.imwrite(str(a.out/f'{n}_{name}.jpg'),c.overlay_frame(image,rr,name+' SYNTHETIC'))
        cv2.imwrite(str(a.out/f'{n}_rear.jpg'),c.overlay_frame(im,rear,'candidate, uncalibrated'))
        results.append(dict(frame=n,front_command=command,front_reason=front['reason'],rear=target,occlusions=cases))
    (a.out/'results.json').write_text(json.dumps(dict(tilt_correction_deg=float(np.rad2deg(angle)),
        fitted_frames=[0],heldout_frames=list(range(1,len(rows))),results=results,
        robot_io=False,calibration_installed=False),indent=2,allow_nan=False))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()

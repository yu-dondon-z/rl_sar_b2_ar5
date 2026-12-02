"""Offline RGB-D replay; synthetic exclusions remove evidence, never renew a frame."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bundle',type=Path);ap.add_argument('capture',type=Path)
    ap.add_argument('intrinsics',type=Path);ap.add_argument('out',type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.bundle.resolve()))
    import camera_check as check
    from dual_camera_perception import intersect_pixels_with_plane,camera_geometry
    from vd5_visual_control import rear_visual_target,front_visual_command
    from vd12_visual_control import supported_front_geometry
    check.torch.set_num_threads(1)
    det=check.VD14RearEvidencePerception(config=check.PerceptionConfig(mode='rhanet',rhacracknet_root=str(check.RHA)),
        segmenter=check.CrackSegmenter(check.ROOT/'rhanet.pth','RHANet_dep','cpu',.90,input_size=(360,640)),
        gun_mask=None,rear_centerline_mode='cross_sections',trailing_distance=.95,max_occlusion_extension=.05)
    fc,rc=[yaml.safe_load((a.bundle/'config'/s).read_text()) for s in ('front_rgb.yaml','rear_d435i.yaml')]
    f=fc['intrinsics'];fk=np.array([[f['fx'],0,f['cx']],[0,f['fy'],f['cy']],[0,0,1]])
    rk=json.loads(a.intrinsics.read_text());k=np.asarray(rk['intrinsic_matrix']);T=np.array(rc['T_base_camera'])
    # Hand-marked approximate line on the standing image, in 640x360 preview coordinates.
    manual=np.array([(298,349),(300,310),(301,285),(304,258),(311,240),(322,231),(335,223),(341,217)])*3
    def paint(im,pts,color):
        if len(pts)>1:cv2.polylines(im,[np.rint(pts).astype(np.int32)],False,color,3)
    def rear_result(meta,im,d):
        r=det.process_rear(meta,im,d);target=None;source=None;reason=r['reason']
        if r['valid']:
            try:
                point,diag=rear_visual_target(r['points_b'],r['ground_plane_b'],.95,.05)
                target=point.tolist();source=diag['rear_target_source']
            except ValueError as e:reason=str(e)
        return r,dict(target_b_m=target,source=source,reason=reason)
    def rear_cases(tag,meta,im,d,work_uv,line_u):
        cases={};panels=[]
        for case in ('original','workpoint_hidden','line_hidden','edge_distractor'):
            img=im.copy();dep=d.copy();h,w=d.shape
            yy,xx=np.indices(d.shape);line=line_u(yy)
            if case in ('workpoint_hidden','line_hidden'):
                hidden=(abs(xx-line)<42)
                if case=='workpoint_hidden':hidden &= abs(yy-work_uv[1])<45
                img[hidden]=(105,107,110);dep[hidden]=np.nan
            if case=='edge_distractor':
                # RGB-only perturbation on the visible floor, no manufactured foreground depth.
                cv2.line(img,(410,0),(465,h-1),(100,100,100),18)
                cv2.line(img,(400,0),(455,h-1),(3,3,3),6)
            r,res=rear_result(meta,img,dep);cases[case]=res
            paint(img,r['waypoints_uv'],(0,230,0));cv2.circle(img,tuple(map(int,work_uv)),7,(0,180,255),2)
            if res['target_b_m'] is not None:
                _,pc=camera_geometry(meta);v=pc[:3,:3].T@(np.array(res['target_b_m'])-pc[:3,3])
                uv=np.asarray(meta['intrinsic_matrix'])@v
                if v[2]>0:cv2.drawMarker(img,tuple(np.rint(uv[:2]/uv[2]).astype(int)),(255,60,240))
            cv2.putText(img,case,(8,27),0,.7,(0,210,255),2);panels.append(img)
        cv2.imwrite(str(a.out/(tag+'_rear.jpg')),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
        return cases
    rows=[]
    for i,rec in enumerate(json.loads((a.capture/'summary.json').read_text())['results']):
        folder=a.capture/str(i);fi=cv2.imread(str(folder/'front.jpg'));ri=cv2.imread(str(folder/'rear.jpg'))
        depth=np.load(folder/'depth_m.npy');assert rk['serial']==rec['rear_serial'] and list(depth.shape[::-1])==rk['image_size']
        rm=dict(intrinsic_matrix=k,T_base_camera=T,depth_unit_m=1.,sequence=rec['rear_frame'],capture_timestamp=rec['rear_receipt'])
        plane=np.array(rec['ground_plane_b']);fr={};panels=[]
        for mode,pl in [('measured',plane),('nominal_comparison',np.array([0,0,1,.55]))]:
            fm=dict(intrinsic_matrix=fk,T_base_camera=fc['T_base_camera'],ground_plane_b=pl,sequence=rec['front_frame'],
                    capture_timestamp=rec['front_receipt'])
            result=det.process_front(fm,fi);uv=np.array(result['waypoints_uv']);cmd=None;err=result['reason']
            if result['valid']:
                try:cmd=front_visual_command(result['points_b'],pl,.20,geometry_fn=supported_front_geometry)[0].tolist()
                except ValueError as e:err=str(e)
            # Densify in image space before applying the same metric-support/fit check.
            m=np.vstack([np.linspace(x,y,20,endpoint=False) for x,y in zip(manual,manual[1:])])
            mp,ok=intersect_pixels_with_plane(m,fk,np.array(fc['T_base_camera']),pl)
            try:ref=front_visual_command(mp[ok&(mp[:,0]>.1)&(mp[:,0]<=3)],pl,.2,geometry_fn=supported_front_geometry)[0].tolist()
            except ValueError:ref=None
            fr[mode]=dict(pre_ramp_command=cmd,reason=err,manual_reference=ref)
            img=fi.copy();paint(img,manual,(255,100,0));paint(img,uv,(0,255,0))
            cv2.putText(img,mode,(30,65),0,1.6,(0,210,255),3);panels.append(cv2.resize(img,(960,540)))
        cv2.imwrite(str(a.out/f'{i}_front.jpg'),np.hstack(panels))
        line=lambda v:302+v*.095
        v=np.arange(480);uv=np.c_[line(v),v]
        pts,ok=intersect_pixels_with_plane(uv,k,T,plane)
        # Locate the nominal station on the manually marked line, not a sensor observation.
        point,_=rear_visual_target(pts[ok][::-1],plane,.95,.05)
        pc=T[:3,:3].T@(point-T[:3,3]);work=(k@pc)[:2]/pc[2]
        rows.append(dict(frame=i,front=fr,rear=rear_cases(str(i),rm,ri,depth,work,line),synthetic_station_uv=work.tolist()))
    archive=Path('outputs/VD2_VISION_DEADLINE_20261106_FaV0ai/20261106_123235_704827')
    rm=json.loads((archive/'working_pair_pair_metadata.json').read_text())['rear']
    ri=cv2.imread(str(archive/'working_pair_rear_latest.png'))
    depth=cv2.imread(str(archive/'working_pair_rear_depth_mm.png'),-1).astype(float)*.001
    depth[depth<=0]=np.nan
    rm=dict(rm,depth_unit_m=1.)
    r,res=rear_result(rm,ri,depth)
    if res['source']!='rear_rgbd_centerline_and_aligned_depth':raise ValueError('archived real positive control did not reproduce')
    K,M=camera_geometry(rm);pc=M[:3,:3].T@(np.array(res['target_b_m'])-M[:3,3]);uv=(K@pc)[:2]/pc[2]
    path=np.asarray(r['waypoints_uv']);order=np.argsort(path[:,1])
    historical=rear_cases('historical_real',rm,ri,depth,uv,lambda v:np.interp(v,path[order,1],path[order,0]))
    # Positive control: same deployed fixture (with fixture metadata, not assigned to field images).
    rm,ri,d=check.read_frame(check.ROOT/'fixture','rear',True)
    from vd12_gun_mask import NearClippedEncoderGunMask
    cfg=json.loads((check.ROOT/'profile.json').read_text());det.gun_mask=NearClippedEncoderGunMask(check.ROOT/'model/robot.urdf',near_m=cfg['mask_clip_m'])
    d=det._depth_m(rm,ri,d);rm=dict(rm,depth_unit_m=1.)
    r,res=rear_result(rm,ri,d);p=np.asarray(res['target_b_m'])
    K,M=camera_geometry(rm);pc=M[:3,:3].T@(p-M[:3,3]);uv=(K@pc)[:2]/pc[2]
    path=np.asarray(r['waypoints_uv']);order=np.argsort(path[:,1])
    fixture=rear_cases('fixture',rm,ri,d,uv,lambda v:np.interp(v,path[order,1],path[order,0],
        left=280,right=208))
    (a.out/'results.json').write_text(json.dumps(dict(stationary=rows,simulation_fixture=fixture,historical_real=historical,
        historical_source=str(archive),
        intrinsic_source=str(a.intrinsics),synthetic_occluder='RGB patch and missing depth; edge case is RGB-only',
        robot_io=False),indent=2,allow_nan=False))


if __name__=='__main__':main()

"""Stationary, camera-only audit. No arm communication. Run beside camera_check.py."""
import json
import numpy as np
import cv2
import camera_check as check
from dual_camera_perception import camera_geometry, rear_ground_roi
from vd12_gun_mask import NearClippedEncoderGunMask

evaluate_pair = check.evaluate


def audit(det, fm, fi, rm, ri, depth, out):
    # Save the exact rectified input and per-camera calibration for future
    # replays; JPEG and historical intrinsics alone are not an exact replay.
    for name,meta,img in (('front',fm,fi),('rear',rm,ri)):
        (out/(name+'_metadata.json')).write_text(json.dumps(meta,indent=2,allow_nan=False))
        if not cv2.imwrite(str(out/(name+'_rgb.png')),img):raise OSError(name)
    def save(name, mask):
        if not cv2.imwrite(str(out/(name+'.png')),np.uint8(mask)*255):
            raise OSError(name)

    predict, extract = det.segmenter.predict_bgr, det._extract_centerline
    masks = {}
    def predict_record(image):
        result=predict(image)
        stream='rear' if image is ri else 'front'
        masks[stream]=result.mask!=0
        return result

    # Front selection wraps _extract_centerline per component. Capture its
    # input to supported_front_centerline instead of the last tried component.
    import vd1_visual_front as front_module
    front_select=front_module.supported_front_centerline
    def front_record(mask,*args,**kwargs):
        masks['front_filtered']=mask!=0
        return front_select(mask,*args,**kwargs)
    def extract_record(mask,*args,**kwargs):
        if det._rear_geometry_context is not None:
            masks['rear_filtered']=mask!=0
        return extract(mask,*args,**kwargs)
    process=det.process_rear
    rear_result={}
    def rear_record(*args):
        result=process(*args)
        rear_result.update(result)
        return result
    det.segmenter.predict_bgr=predict_record
    det._extract_centerline=extract_record
    front_module.supported_front_centerline=front_record
    det.process_rear=rear_record
    try:
        row=evaluate_pair(det,fm,fi,rm,ri,depth,out)
    finally:
        det.segmenter.predict_bgr=predict
        det._extract_centerline=extract
        front_module.supported_front_centerline=front_select
        det.process_rear=process
    d=det._depth_m(rm,ri,depth)
    np.save(out/'depth_m.npy',d,allow_pickle=False)
    masks['rear_valid_depth']=np.isfinite(d)
    k,t=camera_geometry(rm)
    if 'ground_plane_b' in rear_result:
        ground,_=rear_ground_roi(d,k,t,rear_result['ground_plane_b'],det.config)
        masks['rear_surface']=ground
        if 'rear' in masks: masks['rear_detected_on_surface']=masks['rear'] & ground
    for name,mask in masks.items(): save(name,mask)
    row.update(mask_pixels={n:int(m.sum()) for n,m in masks.items()},
               ground_plane_b=rear_result.get('ground_plane_b'),gun_occlusion='unknown_no_encoders')
    # Only the bundled simulation fixture carries synchronized arm samples.
    # Compare the projected exclusion separately; never feed fixture q to live capture.
    if 'capture_sim_time_s' in rm and 'arm_joint_positions_rad' in rm:
        cfg=json.loads((check.ROOT/'profile.json').read_text())
        gun=NearClippedEncoderGunMask(check.ROOT/'model/robot.urdf',near_m=cfg['mask_clip_m'])
        mask,_=gun.project(rm,k,t,d.shape)
        save('fixture_projected_tool_exclusion',mask)
        row['fixture_tool_exclusion_pixels']=int(mask.sum())
    return row


if __name__=='__main__':
    check.evaluate=audit
    raise SystemExit(check.main())

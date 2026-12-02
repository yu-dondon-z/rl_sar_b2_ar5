"""Stationary VD22 camera diagnostic. No actor, arm client, or motor commands."""
import argparse
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LIB = ROOT/'python'
RHA = LIB/'vision/rhacracknet'
sys.path[:0] = list(map(str, (LIB, LIB/'vision', RHA)))
from run_dual_camera_bridge import read_frame, overlay_frame
from run_vd1_dual_camera_bridge import process_pair
from vd14_visual_rear import VD14RearEvidencePerception
from vd5_visual_control import rear_visual_target
from dual_camera_perception import PerceptionConfig
from realtime_segmenter import RealtimeSegmenter as CrackSegmenter


def evaluate(detector, fm, front, rm, rear, depth, output):
    start = time.monotonic()
    f, r = process_pair(detector, fm, front, rm, rear, depth)
    elapsed = time.monotonic()-start
    point = None
    source = None
    reason = r.get('reason')
    if r.get('valid'):
        try:
            p, details = rear_visual_target(r['points_b'], r['ground_plane_b'], .95, .05)
            point, source = p.tolist(), details['rear_target_source']
        except ValueError as e:
            reason = str(e)
    for name, img, result in [('front',front,f),('rear',rear,r)]:
        if not cv2.imwrite(str(output/(name+'.jpg')),img) or not cv2.imwrite(
                str(output/(name+'_overlay.jpg')),overlay_frame(img,result,name+' CAMERA ONLY')):
            raise OSError('cannot save diagnostic image')
    return dict(front_valid=f.get('valid',False), front_reason=f.get('reason'),
                rear_valid=r.get('valid',False), rear_reason=r.get('reason'),ground_plane_b=r.get('ground_plane_b'),
                seam_point_b_m=point, point_source=source, point_reason=None if point else reason,
                encoder_mask_enabled=False, motion_compensation=False,
                inference_geometry_ms=round(elapsed*1000,1), front_receipt=fm['capture_timestamp'],
                rear_receipt=rm['capture_timestamp'], receipt_skew_ms=round(
                    abs(rm['capture_timestamp']-fm['capture_timestamp'])*1000,1),
                completed_monotonic=start+elapsed)


def rear_clock(r):
    rgb, depth = r['device_time_ms'], r['depth_device_time_ms']
    same = r['timestamp_domain'] == r['depth_timestamp_domain']
    finite = np.isfinite(rgb) and np.isfinite(depth)
    delta = float(rgb-depth) if same and finite else None
    reason = ('different_clock_domains' if not same else 'nonfinite_timestamp' if not finite
              else 'over_40ms' if abs(delta)>40 else None)
    return dict(rear_frame=r['number'], rgb_domain=r['timestamp_domain'],
                depth_domain=r['depth_timestamp_domain'], rgb_ms=float(rgb) if np.isfinite(rgb) else None,
                depth_ms=float(depth) if np.isfinite(depth) else None, rgb_minus_depth_ms=delta, reject=reason)


def main(argv=None,pair_fn=None,passive_io=False):
    from cropped_thinning import install
    install()
    pair_fn=pair_fn or evaluate
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fixture','live'])
    p.add_argument('--pairs',type=int,default=5)
    p.add_argument('--timeout',type=float,default=30)
    p.add_argument('--interface',default='eth0')
    p.add_argument('--warmup-seconds',type=float,default=2.,
                   help='discard startup frames without altering their timestamps')
    a=p.parse_args(argv)
    if a.pairs<1 or not 0<a.timeout<=300 or not 0<=a.warmup_seconds<a.timeout:
        p.error('invalid sample count, warmup or timeout')
    if a.mode=='live' and socket.gethostname().split('.')[0]!='unitree-b2-pc4':
        p.error('live mode requires B2 PC4')
    out=Path(tempfile.mkdtemp(prefix='camera_check_',dir=ROOT))
    print('output:',out,flush=True)
    torch.set_num_threads(1)
    detector=VD14RearEvidencePerception(config=PerceptionConfig(mode='rhanet',rhacracknet_root=str(RHA)),
        segmenter=CrackSegmenter(ROOT/'rhanet.pth','RHANet_dep','auto',.90,input_size=(360,640)),
        gun_mask=None,rear_centerline_mode='cross_sections',trailing_distance=.95,max_occlusion_extension=.05,
        rgb_flanks_without_depth=True)
    rows=[]; clocks=[]; err=None; stop=threading.Event(); threads=[]
    try:
        if a.mode=='fixture':
            fm,f,_=read_frame(ROOT/'fixture','front',False)
            rm,r,d=read_frame(ROOT/'fixture','rear',True)
            rows.append(pair_fn(detector,fm,f,rm,r,d,out))
        else:
            from cameras import Capture, FrontDecoder, calibration, front_loop, rear_loop, paired_metadata
            fc,rc=[calibration(ROOT/'config'/name) for name in ('front_rgb.yaml','rear_d435i.yaml')]
            front,rear=Capture(),Capture()
            decoder=FrontDecoder(fc)
            for fn,args in ((front_loop,(front,stop,a.interface,fc)),(rear_loop,(rear,stop,rc))):
                worker=threading.Thread(target=fn,args=args,daemon=True)
                worker.start(); threads.append(worker)
            started=time.monotonic()
            deadline=started+a.timeout; last=(-1,-1); generation=time.time_ns()
            while len(rows)<a.pairs:
                f,fe=front.get(); r,re=rear.get()
                if time.monotonic()>deadline:
                    raise RuntimeError(f'timeout: pairs={len(rows)}, front={fe!r}, rear={re!r}')
                if time.monotonic()-started<a.warmup_seconds:
                    stop.wait(.01);continue
                if r is not None:
                    if not clocks or clocks[-1]['rear_frame']!=r['number']:
                        clocks.append(rear_clock(r))
                        if clocks[-1]['reject'] and len(clocks)<=3:
                            print('rear clock:',json.dumps(clocks[-1]),flush=True)
                    if clocks[-1]['reject']:
                        stop.wait(.005);continue
                if (not f or not r or f['number']<=last[0] or r['number']<=last[1]
                        or abs(f['received']-r['received'])>.04 or time.monotonic()-min(f['received'],r['received'])>1.):
                    stop.wait(.005);continue
                fm,rm=paired_metadata(f,r,fc,rc,generation,len(rows),time.monotonic())
                folder=out/str(len(rows));folder.mkdir()
                row=pair_fn(detector,fm,decoder.decode(f)['image'],rm,r['image'],r['depth'],folder)
                last=(f['number'],r['number'])
                row.update(front_frame=last[0],rear_frame=last[1],rear_serial=r['serial'],
                           oldest_receipt_to_result_ms=round(1000*(row['completed_monotonic']-min(f['received'],r['received'])),1))
                rows.append(row);print(json.dumps(row),flush=True)
    except Exception as e:
        err=str(e)
    finally:
        stop.set()
        for thread in threads: thread.join(2)
        summary=dict(mode=a.mode,pairs=len(rows),error=err,results=rows,rear_clock_samples=clocks,
                     warmup_seconds=a.warmup_seconds,
                     rear_clock_rejected=sum(c['reject'] is not None for c in clocks),
                     path_valid_pairs=sum(bool(r['front_valid'] and r['rear_valid']) for r in rows),
                     valid_pairs=sum(bool(r['front_valid'] and r['rear_valid'] and
                                          r['seam_point_b_m'] is not None) for r in rows),
                     validity_scope='paired_paths_and_rear_workpoint_not_semantic_seam_or_motion_acceptance',
                     z1_opened=passive_io,actor_loaded=False)
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        print('pairs:',len(rows),'valid:',summary['valid_pairs'],'rear clock rejected:',
              summary['rear_clock_rejected'],'/',len(clocks),'error:',err)
    return 2 if err or not summary['valid_pairs'] else 0


if __name__=='__main__':
    raise SystemExit(main())

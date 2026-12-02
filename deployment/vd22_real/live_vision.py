"""Separate camera/inference process. Receives encoders from the sole IO owner.

This process never calls vd2_open/acquire/command or constructs a Z1 client.
"""
from collections import deque
import json
import os
from pathlib import Path
import queue
import threading
import time


class FrontDecoder360:
    """Rectify 1920x1080 front JPEG directly to 640x360 (RHANet native input).

    cv2.initUndistortRectifyMap uses K_360 as the target pinhole camera matrix,
    so every pixel in the 640x360 output has exact undistorted pinhole intrinsics
    K_360 while avoiding redundant 1080p remap, resize, ROI, HSV, and thinning.
    """
    SCALE = 3.0
    SIZE = (640, 360)

    def __init__(self, config):
        import numpy as np
        self.distortion = np.asarray(config['intrinsics']['distortion'], dtype=float)
        self.maps = None
        self.k_360 = None
        self.cached = None

    def decode(self, sample):
        import cv2
        import numpy as np
        if self.cached is not None and self.cached['number'] == sample['number']:
            return self.cached
        image = cv2.imdecode(np.frombuffer(sample['jpeg'], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('B2 front JPEG decode failed')
        if image.shape[:2] != (1080, 1920):
            raise ValueError('front calibration is for 1920x1080; recalibrate changed resolution')
        if self.maps is None:
            k = np.asarray(sample['k'], dtype=float)
            k360 = k.copy()
            k360[0, 0] /= self.SCALE
            k360[1, 1] /= self.SCALE
            k360[0, 2] = (k[0, 2] + 0.5) / self.SCALE - 0.5
            k360[1, 2] = (k[1, 2] + 0.5) / self.SCALE - 0.5
            self.k_360 = k360
            self.maps = cv2.initUndistortRectifyMap(
                k, self.distortion, None, k360, self.SIZE, cv2.CV_32FC1)
        self.cached = dict(sample, k=self.k_360,
                           image=cv2.remap(image, *self.maps, interpolation=cv2.INTER_LINEAR))
        return self.cached


def latest(output, value):
    try:
        output.put_nowait(value)
    except queue.Full:
        try:
            output.get_nowait()
        except queue.Empty:
            pass
        try:
            output.put_nowait(value)
        except queue.Full:
            pass


def _save_snapshot(run_dir, fi, ri, depth, rear_mask, packet, front_mask=None):
    import cv2
    import numpy as np
    opts = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    cv2.imwrite(str(run_dir / 'front_latest.png'), fi, opts)
    front_vis = fi.copy()
    if front_mask is not None and front_mask.shape[:2] == front_vis.shape[:2]:
        front_vis[front_mask > 0] = (0, 220, 0)
    for u, v in (packet.get('front', {}).get('waypoints_uv') or []):
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < front_vis.shape[1] and 0 <= vi < front_vis.shape[0]:
            cv2.circle(front_vis, (ui, vi), 2, (255, 255, 0), -1)
    cv2.imwrite(str(run_dir / 'front_overlay_latest.png'), front_vis, opts)
    rear_vis = ri.copy()
    uvs = packet.get('rear', {}).get('waypoints_uv') or []
    for u, v in uvs:
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < rear_vis.shape[1] and 0 <= vi < rear_vis.shape[0]:
            cv2.circle(rear_vis, (ui, vi), 2, (0, 255, 0), -1)
    cv2.imwrite(str(run_dir / 'rear_latest.png'), rear_vis, opts)
    if rear_mask is not None:
        cv2.imwrite(str(run_dir / 'rear_mask_latest.png'), rear_mask, opts)
    depth_mm = np.nan_to_num(np.clip(depth * 1000.0, 0, 65535)).astype(np.uint16)
    cv2.imwrite(str(run_dir / 'rear_depth_mm.png'), depth_mm, opts)
    rear = packet.get('rear', {})
    front = packet.get('front', {})
    rpts = np.asarray(rear.get('points_b') or [], dtype=float)
    fpts = np.asarray(front.get('points_b') or [], dtype=float)
    summary = dict(
        valid=bool(packet.get('valid')),
        rear_valid=bool(rear.get('valid')),
        rear_reason=rear.get('reason'),
        rear_x_range=[float(rpts[:, 0].min()), float(rpts[:, 0].max())] if len(rpts) else None,
        rear_y_range=[float(rpts[:, 1].min()), float(rpts[:, 1].max())] if len(rpts) else None,
        rear_n_points=int(len(rpts)),
        rear_plane=rear.get('ground_plane_b'),
        rear_component_fallback=rear.get('rear_component_fallback'),
        rear_component_candidates=rear.get('rear_component_candidates'),
        front_valid=bool(front.get('valid')),
        front_reason=front.get('reason'),
        front_x_range=[float(fpts[:, 0].min()), float(fpts[:, 0].max())] if len(fpts) else None,
        front_y_range=[float(fpts[:, 1].min()), float(fpts[:, 1].max())] if len(fpts) else None,
        front_n_points=int(len(fpts)),
    )
    (run_dir / 'latest_vision_diag.json').write_text(json.dumps(summary, indent=2))


def worker(root, device, interface, incoming, outgoing, stop, display=False, run_dir=None):
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    from board import Pipeline
    from cameras import Capture, calibration, front_loop, rear_loop, paired_metadata
    from front_geometry import metadata_with_imu, BoardRearPerception
    threads = []
    snap_q = queue.Queue(maxsize=1) if run_dir is not None else None
    try:
        root = Path(root)
        pipe = Pipeline(device, load_actor=False)
        # Restore VD12 multi-component fallback on live board without foot-force odometry
        p_old = pipe.perception
        pipe.perception = BoardRearPerception(
            config=p_old.config, segmenter=p_old.segmenter, gun_mask=p_old.gun_mask,
            rear_centerline_mode=p_old.rear_centerline_mode,
            trailing_distance=p_old.trailing_distance,
            max_occlusion_extension=p_old.max_occlusion_extension,
            rgb_flanks_without_depth=p_old.rgb_flanks_without_depth,
            real_max_occlusion_extension=.28)
        fc, rc = [calibration(root/'config'/name) for name in ('front_rgb.yaml','rear_d435i.yaml')]
        front, rear = Capture(), Capture()
        decoder = FrontDecoder360(fc)
        history = deque(maxlen=1500)
        lock = threading.Lock()
        def feedback():
            while not stop.is_set():
                try:
                    row = incoming.get(timeout=.1)
                    with lock:
                        history.append(row)
                except queue.Empty:
                    pass
        def snap_writer():
            out_dir = Path(run_dir)
            while not stop.is_set():
                try:
                    args = snap_q.get(timeout=.2)
                except queue.Empty:
                    continue
                try:
                    _save_snapshot(out_dir, *args)
                except Exception:
                    pass
        for fn, args in ((feedback,()), (front_loop,(front,stop,interface,fc)), (rear_loop,(rear,stop,rc))):
            thread = threading.Thread(target=fn, args=args, daemon=True)
            thread.start(); threads.append(thread)
        if snap_q is not None:
            t_snap = threading.Thread(target=snap_writer, daemon=True)
            t_snap.start(); threads.append(t_snap)
        generation, sequence, previous = time.time_ns(), 0, (-1,-1)
        last_snap = 0.
        latest(outgoing, dict(kind='initialized'))
        while not stop.is_set():
            f, fe = front.get(); r, re = rear.get()
            fe_err = fe if fe and fe != 'waiting for camera' else ''
            re_err = re if re and re != 'waiting for camera' else ''
            if fe_err or re_err:
                err_msg = '; '.join(x for x in (f'front: {fe_err}' if fe_err else '', f'rear: {re_err}' if re_err else '') if x)
                latest(outgoing, dict(kind='invalid', reason='camera stream error: ' + err_msg,
                                      completed=time.monotonic()))
                stop.wait(.05); continue
            if f is None or r is None:
                stop.wait(.01); continue
            now_chk = time.monotonic()
            if f['number'] <= previous[0] or r['number'] <= previous[1]:
                stale_cams = [name for name, s in (('front', f), ('rear', r)) if now_chk - s['received'] > .8]
                if stale_cams:
                    latest(outgoing, dict(kind='invalid',
                                          reason='camera stream stalled: ' + ','.join(stale_cams),
                                          capture_timestamps=[f['received'], r['received']],
                                          completed=now_chk))
                    stop.wait(.05); continue
                stop.wait(.003); continue
            # At 15 fps rear (66.7 ms period) vs ~26 fps front (38.5 ms period),
            # wait briefly while both streams are fresh so the next arriving frame
            # lands within the strict 40 ms host-receipt pairing window.
            if abs(f['received'] - r['received']) > .038 and now_chk - min(f['received'], r['received']) < .35:
                stop.wait(.004); continue
            with lock:
                rows = list(history)
            if not rows or rows[-1]['b2_receipt'] < max(f['received'],r['received']):
                stop.wait(.003); continue
            try:
                arm = min(rows, key=lambda h:abs(h['z1_receipt']-r['received']))
                preceding = [h for h in rows if h['b2_receipt'] <= f['received']]
                if not preceding or abs(arm['z1_receipt']-r['received']) > .04:
                    raise ValueError('capture-time encoder/IMU feedback unavailable')
                imu = preceding[-1]
                fm, rm = paired_metadata(f,r,fc,rc,generation,sequence,time.monotonic())
                previous = f['number'], r['number']
                fm = metadata_with_imu(fm,imu['gravity_b'],imu['b2_receipt'],pipe.cfg['front_nominal_base_height_m'])
                rm.update(arm_joint_names=pipe.mask.joint_names,
                          arm_joint_positions_rad=[arm['q'][i] for i in pipe.arm],
                          arm_encoder_timestamp=arm['z1_receipt'],
                          arm_timestamp_basis='controller_reply_not_motor_sample')
                decoded = decoder.decode(f)
                fi = decoded['image']
                fm['intrinsic_matrix'] = decoded['k'].tolist()
                packet = pipe.packet(fm,fi,rm,r['image'],r['depth'])
                now_done = time.monotonic()
                latest(outgoing,dict(kind='packet',packet=packet,completed=now_done))
                if snap_q is not None and now_done - last_snap >= 2.5:
                    mask_copy = getattr(pipe.perception.segmenter, 'last_diagnostic_mask', None)
                    fmask_copy = getattr(pipe.perception, 'last_front_diagnostic_mask', None)
                    try:
                        snap_q.put_nowait((fi.copy(), r['image'].copy(), r['depth'].copy(),
                                           None if mask_copy is None else mask_copy.copy(), packet,
                                           None if fmask_copy is None else fmask_copy.copy()))
                        last_snap = now_done
                    except queue.Full:
                        pass
                if display:
                    from run_dual_camera_bridge import overlay_frame
                    cv2.imshow('VD22 front',overlay_frame(fi,packet['front'],'front'))
                    cv2.imshow('VD22 rear',overlay_frame(r['image'],packet['rear'],'rear'))
                    cv2.waitKey(1)
                sequence += 1
            except ValueError as exc:
                latest(outgoing,dict(kind='invalid',reason=str(exc),
                                    capture_timestamps=[f['received'],r['received']],
                                    completed=time.monotonic()))
                stop.wait(.005)
    except Exception as exc:
        latest(outgoing,dict(kind='fatal',reason=repr(exc)))
    finally:
        stop.set()
        for thread in threads:
            thread.join(1)

#!/usr/bin/env python3
"""Isolated paired RGB/RGB-D pure-vision bridge for VE1 (B2 + ROKAE AR5 7-DOF).

Receives ONLY rendered/captured front RGB, rear RGB-D, fixed camera calibration,
and capture-time 7-DOF arm encoders for gun self-exclusion. Never reads world pose
or ground-truth road coordinates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / 'vision'))
sys.path.insert(0, str(SCRIPTS_DIR / 'vision/rhacracknet'))

from run_vd1_dual_camera_bridge import process_pair


def main():
    import cv2
    import numpy as np
    from dual_camera_perception import PerceptionConfig
    from run_dual_camera_bridge import (
        SCHEMA,
        capture_key,
        depth_panel,
        overlay_frame,
        parse_args,
        read_frame,
        result_with_capture,
        write_json_atomic,
    )
    from ve1_gun_mask import VE1NearClippedEncoderGunMask, make_ve1_perception

    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument('--front-nominal-height-m', type=float)
    extra.add_argument('--gun-mask-urdf', type=Path, required=True)
    extra.add_argument('--gun-mask-near-plane-m', type=float, default=0.07)
    extra.add_argument('--rear-centerline-mode', choices=('skeleton', 'cross_sections'), default='cross_sections')
    extra.add_argument('--rear-work-distance-m', type=float, default=0.95)
    extra.add_argument('--rear-target-occlusion-extension-m', type=float, default=0.05)
    ve1_args, remaining = extra.parse_known_args()
    sys.argv[1:] = remaining
    args = parse_args()

    root = args.rhacracknet_root.expanduser().resolve()
    sys.path.insert(0, str(root))
    segmenter = None
    if args.mode == 'rhanet':
        from crack_inference import CrackSegmenter
        segmenter = CrackSegmenter(
            args.checkpoint, args.model, args.device, args.threshold,
            input_size=(args.input_height, args.input_width),
        )
        segmenter.warmup(args.input_height, args.input_width)

    gun_mask = VE1NearClippedEncoderGunMask(
        ve1_args.gun_mask_urdf, near_m=ve1_args.gun_mask_near_plane_m
    )
    perception = make_ve1_perception(
        config=PerceptionConfig(mode=args.mode, rhacracknet_root=str(root)),
        segmenter=segmenter,
        gun_mask=gun_mask,
        rear_centerline_mode=ve1_args.rear_centerline_mode,
        trailing_distance=ve1_args.rear_work_distance_m,
        max_occlusion_extension=ve1_args.rear_target_occlusion_extension_m,
    )

    exchange = args.exchange_dir.expanduser().resolve()
    exchange.mkdir(parents=True, exist_ok=True)
    last_key = status_key = None
    processed = 0
    print('[VE1 Dual vision] pure-vision front RGB + rear RGB-D bridge ready (7-DOF AR5 mask).', flush=True)
    write_json_atomic(
        exchange / 'vision_ready.json',
        dict(
            ready=True,
            mode=args.mode,
            model=args.model if segmenter else None,
            tool_target_mode='rear_seam_direct',
            arm_dof=7,
            requires_tcp_markers=False,
            visual_tcp_feedback=False,
            timestamp=time.time(),
        ),
    )
    with (exchange / 'dual_vision_packets.jsonl').open('a', encoding='utf-8') as history:
        try:
            while args.max_frames == 0 or processed < args.max_frames:
                try:
                    front_meta, front_rgb, _ = read_frame(exchange, 'front', False)
                    rear_meta, rear_rgb, rear_depth = read_frame(exchange, 'rear', True)
                    key = capture_key(front_meta)
                    if key != capture_key(rear_meta) or key == last_key:
                        time.sleep(args.poll_period)
                        continue
                    if abs(front_meta['capture_timestamp'] - rear_meta['capture_timestamp']) > 0.04:
                        raise ValueError('paired camera captures differ by more than 40 ms')
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                    time.sleep(args.poll_period)
                    continue

                last_key = key
                processed += 1
                start = time.monotonic()
                oldest_capture = min(front_meta['capture_timestamp'], rear_meta['capture_timestamp'])
                if start - oldest_capture > args.max_frame_age_s or oldest_capture > start + 0.01:
                    rear = dict(valid=False, reason='capture timestamp is stale or in the future')
                    front = dict(rear)
                else:
                    front, rear = process_pair(
                        perception, front_meta, front_rgb,
                        rear_meta, rear_rgb, rear_depth,
                        ve1_args.front_nominal_height_m,
                    )
                front = result_with_capture(front, front_meta)
                rear = result_with_capture(rear, rear_meta)
                now = time.monotonic()
                age = now - oldest_capture
                if age > args.max_frame_age_s:
                    for result in (front, rear):
                        result.update(valid=False, reason='capture expired during processing')
                valid = bool(front['valid'] and rear['valid'])
                reason = (
                    'paired front steering and rear seam measurements valid'
                    if valid
                    else f"front: {front['reason']}; rear: {rear['reason']}"
                )
                packet = dict(
                    schema=SCHEMA,
                    timestamp=time.time(),
                    capture_generation=key[0],
                    mode=args.mode,
                    model=args.model if segmenter else None,
                    front=front,
                    rear=rear,
                    valid=valid,
                    reason=reason,
                    processing_ms=1000.0 * (now - start),
                    capture_age_s=age,
                    tool_target_mode='rear_seam_direct',
                    visual_tcp_feedback=False,
                    requires_tcp_markers=False,
                )
                write_json_atomic(exchange / 'latest_dual_trajectory.json', packet)
                write_json_atomic(
                    exchange / 'latest_vision_status.json',
                    dict(
                        schema=SCHEMA,
                        valid=valid,
                        reason=reason,
                        front_sequence=front['sequence'],
                        rear_sequence=rear['sequence'],
                        mode=args.mode,
                        processing_ms=packet['processing_ms'],
                        capture_age_s=age,
                        tool_target_mode='rear_seam_direct',
                        requires_tcp_markers=False,
                    ),
                )
                history.write(json.dumps(packet, allow_nan=False) + '\n')
                history.flush()
                if (valid, reason) != status_key or processed % 25 == 0:
                    print(
                        f"[VE1 Dual vision] pair={key} {'VALID' if valid else 'WAIT'} "
                        f"age={age:.3f}s processing={packet['processing_ms']:.1f}ms {reason}",
                        flush=True,
                    )
                    status_key = (valid, reason)

                if args.save_overlay or args.display:
                    rear_overlay = overlay_frame(rear_rgb, rear, 'Rear RGB-D / observed seam')
                    try:
                        control = json.loads((exchange / 'latest_control_status.json').read_text())
                        control_age = time.monotonic() - control['control_update_monotonic_s']
                        if 0.0 <= control_age <= 2.0:
                            waiting = control['control_state'] == 'rear_support_wait'
                            text = 'Control: ' + ('WAIT - work point not supported' if waiting else control['control_state'])
                            cv2.putText(
                                rear_overlay, text, (10, 111), cv2.FONT_HERSHEY_SIMPLEX,
                                0.43, (0, 190, 255) if waiting else (0, 220, 0), 1, cv2.LINE_AA,
                            )
                    except (OSError, KeyError, TypeError, ValueError):
                        pass
                    exclusion = np.asarray(rear.get('gun_exclusion_contour_uv', []), dtype=np.int32)
                    if exclusion.ndim == 2 and exclusion.shape[1] == 2 and len(exclusion) >= 3:
                        cv2.polylines(rear_overlay, [exclusion], True, (255, 100, 20), 2, cv2.LINE_AA)
                        cv2.putText(
                            rear_overlay, 'Blue: AR5 rod excluded (7-DOF encoders)', (10, 84),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 100, 20), 1, cv2.LINE_AA,
                        )
                    panels = [
                        overlay_frame(front_rgb, front, 'Front RGB / steering'),
                        rear_overlay,
                        depth_panel(rear_depth, float(rear_meta.get('depth_unit_m', 0.001))),
                    ]
                    height = min(360, front_rgb.shape[0], rear_rgb.shape[0])
                    panel = np.hstack([cv2.resize(item, (640, height)) for item in panels])
                    if args.save_overlay:
                        tmp = exchange / f'.latest_dual_overlay.{os.getpid()}.tmp.png'
                        if cv2.imwrite(str(tmp), panel):
                            tmp.replace(exchange / 'latest_dual_overlay.png')
                    if args.display:
                        window = 'VE1 B2+AR5: front RGB | rear seam target | rear depth'
                        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                        if processed == 1:
                            cv2.resizeWindow(window, 1280, 300)
                            cv2.moveWindow(window, 40, 80)
                        cv2.imshow(window, panel)
                        if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                            break
        except KeyboardInterrupt:
            pass
        finally:
            if args.display:
                cv2.destroyAllWindows()
            write_json_atomic(
                exchange / 'vision_finished.json',
                dict(
                    processed_pairs=processed,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    mode=args.mode,
                    tool_target_mode='rear_seam_direct',
                ),
            )


if __name__ == '__main__':
    main()

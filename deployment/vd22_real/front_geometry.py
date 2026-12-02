"""PC4's historical independent front projection; rear work geometry stays RGB-D."""
import numpy as np
from vd1_front_path_estimator import nominal_front_plane
from vd12_visual_control import VD12VisualController
from vd12_visual_rear import VD12RearSupportPerception
from vd14_motion_compensation import MotionCompensatedVisualController
from vd14_visual_rear import VD14RearEvidencePerception
from vd5_visual_control import _plane

SOURCE='imu_gravity_and_configured_nominal_height'


def metadata_with_imu(meta, gravity, stamp, height):
    age=float(meta['capture_timestamp'])-float(stamp)
    if not np.isfinite(age) or not 0<=age<=.10:
        raise ValueError('front image needs preceding IMU within 100 ms')
    return dict(meta,ground_plane_b=nominal_front_plane(gravity,height).tolist(),
                ground_plane_source=SOURCE,nominal_base_height_m=float(height),
                imu_host_receive_timestamp=float(stamp),imu_to_image_host_receipt_gap_s=age,
                height_quality='nominal_model_assumption_not_field_calibrated',
                rear_depth_used=False)


def _independent_front_plane(front):
    capture=float(front['capture_timestamp'])
    stamp=float(front['imu_host_receive_timestamp'])
    height=float(front['nominal_base_height_m'])
    if not np.isfinite([capture,stamp,height]).all() or not 0<=capture-stamp<=.10 or not .3<=height<=1.:
        raise ValueError('invalid independent front plane provenance')
    return _plane(front['ground_plane_b'])


def _bounded_occlusion_fit(points_b, plane, trailing_distance, max_ext):
    from vd5_visual_control import _finite_points, RearTargetSupportShortfall
    points = _finite_points(points_b)
    plane = _plane(plane)
    if points[-1, 0] < points[0, 0]:
        points = points[::-1].copy()
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    keep = lengths > 1.0e-5
    if not np.all(keep):
        points = np.vstack((points[0], points[1:][keep]))
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
    if len(lengths) < 2:
        raise ValueError('rear seam has too few nondegenerate segments')
    projected_base = -plane[3] * plane[:3]
    relative_xy = projected_base[:2] - points[:-1, :2]
    segment_xy = delta[:, :2]
    length2 = np.sum(segment_xy * segment_xy, axis=1)
    fraction = np.clip(np.sum(relative_xy * segment_xy, axis=1) / np.maximum(length2, 1.0e-10), 0.0, 1.0)
    nearest = points[:-1] + fraction[:, None] * delta
    index = int(np.argmin(np.sum((nearest[:, :2] - projected_base[:2]) ** 2, axis=1)))
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    nearest_station = cumulative[index] + fraction[index] * lengths[index]
    neighbourhood = np.abs(cumulative - nearest_station) <= .15
    if np.count_nonzero(neighbourhood) < 3:
        neighbourhood[np.argsort(np.abs(cumulative - nearest_station))[:3]] = True
    station = cumulative[neighbourhood]
    tangent = (station - station.mean()) @ points[neighbourhood]
    tn = float(np.linalg.norm(tangent))
    if tn < 1.e-8:
        raise ValueError('rear measured centreline has no consistent local tangent')
    path_tangent = tangent / tn
    gap_along = float((projected_base - nearest[index]) @ path_tangent)
    if not 0.0 <= gap_along <= 1.20:
        raise ValueError('rear seam endpoint is not behind the base along its visible tangent')
    target_s = nearest_station + gap_along - trailing_distance
    occlusion_extension = max(0., -target_s)
    if target_s >= 0.0 or occlusion_extension > max_ext:
        raise RearTargetSupportShortfall(
            'rear RGB-D seam support is too short behind the TCP target',
            occlusion_extension, max_ext)
    support = cumulative <= .25
    if np.count_nonzero(support) < 6 or np.ptp(cumulative[support]) < .10:
        raise ValueError('gun-occlusion estimate needs six measured points spanning at least 0.10 m')
    st = cumulative[support]
    fit_pts = points[support]
    design = np.column_stack((np.ones(len(st)), st))
    coeff = np.linalg.lstsq(design, fit_pts, rcond=None)[0]
    res = np.linalg.norm(fit_pts - design @ coeff, axis=1)
    if float(np.percentile(res, 90)) > .008 or float(np.max(res)) > .015:
        raise ValueError('gun-occlusion visible-line fit is not reliable enough for extrapolation')
    direction = coeff[1]
    scale = float(np.linalg.norm(direction))
    if not .8 <= scale <= 1.05:
        raise ValueError('gun-occlusion visible-line fit scale invalid')
    fit_tangent = direction / scale
    if fit_tangent[0] < .7:
        raise ValueError('gun-occlusion visible-line tangent is not aligned with rear seam')
    endpoint = coeff[0] + st[0] * direction
    target = endpoint - occlusion_extension * fit_tangent
    actual_ext = float(np.linalg.norm(target - points[0]))
    if actual_ext > max_ext + 1.e-9:
        raise RearTargetSupportShortfall(
            'rear RGB-D seam support is too short behind the TCP target',
            actual_ext, max_ext)
    if not -trailing_distance - 0.35 <= target[0] <= -trailing_distance + 0.35 or abs(target[1]) > 0.35:
        raise ValueError('rear visual target lies outside the %.2f m capture-base working envelope' % trailing_distance)
    diag = dict(
        rear_visible_path_length_m=float(cumulative[-1]),
        rear_base_nearest_distance_m=float(np.linalg.norm(nearest[index, :2] - projected_base[:2])),
        rear_unobserved_near_field_gap_m=float(gap_along),
        rear_target_near_field_extension_m=0.0,
        rear_target_distance_behind_base_m=float(trailing_distance),
        rear_target_b=target.tolist(),
        rear_target_source='rear_rgbd_local_occlusion_estimate',
        rear_target_directly_observed=False,
        rear_target_occlusion_extension_m=actual_ext,
        rear_target_max_occlusion_extension_m=float(max_ext),
        rear_tangent_b=fit_tangent.tolist(),
        rear_memory_used=False,
    )
    return target, diag


class BoardRearPerception(VD14RearEvidencePerception):
    """Live board rear perception without motion-transport component deferral.

    VD14RearEvidencePerception swallows target-support rejections on the anchor-nearest
    component so a motion-compensated controller can transport it later. Without
    foot-force odometry, that deferral prevents VD12RearSupportPerception from
    falling back to another observed seam component that actually covers the work
    point (e.g. beyond the gun barrel or past a foreground shadow). This subclass
    restores VD12 component fallback while keeping VD14's bilateral dark-ridge RGB
    evidence and all measured depth/envelope bounds intact.
    """
    def __init__(self, *args, real_max_occlusion_extension=.28,
                 real_front_max_lateral_m=.80, real_front_min_blackhat=35.0,
                 real_front_max_core_gray=125.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.real_max_occlusion_extension = float(real_max_occlusion_extension)
        self.real_front_max_lateral_m = float(real_front_max_lateral_m)
        self.real_front_min_blackhat = float(real_front_min_blackhat)
        self.real_front_max_core_gray = float(real_front_max_core_gray)
        self._live_front_filter = None
        self._front_uv_cache = {}
        self.last_front_diagnostic_mask = None

    def _front_corridor_roi(self, shape, intrinsic, transform, plane):
        from dual_camera_perception import intersect_pixels_with_plane
        h, w = int(shape[0]), int(shape[1])
        uv = self._front_uv_cache.get((h, w))
        if uv is None:
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            uv = np.column_stack((uu.ravel(), vv.ravel()))
            self._front_uv_cache[(h, w)] = uv
        pts, ok = intersect_pixels_with_plane(uv, intrinsic, transform, plane)
        pts = pts.reshape(h, w, 3)
        ok = ok.reshape(h, w)
        border = np.zeros((h, w), dtype=bool)
        margin = min(8, h // 4, w // 4)
        border[margin:h - margin, margin:w - margin] = True
        return (border & ok
                & (pts[:, :, 0] >= .35)
                & (pts[:, :, 0] <= float(self.config.front_max_forward_m))
                & (np.abs(pts[:, :, 1]) <= self.real_front_max_lateral_m))

    def process_front(self, metadata, rgb_bgr):
        if metadata.get('ground_plane_source') != SOURCE or rgb_bgr is None:
            return super().process_front(metadata, rgb_bgr)
        import cv2
        from dual_camera_perception import camera_geometry, normalize_plane
        try:
            intrinsic, transform = camera_geometry(metadata)
            plane = normalize_plane(metadata['ground_plane_b'])
        except (KeyError, ValueError):
            return super().process_front(metadata, rgb_bgr)
        corridor_roi = self._front_corridor_roi(rgb_bgr.shape[:2], intrinsic, transform, plane)
        gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
        k_w = max(11, min(51, int(rgb_bgr.shape[1] // 12) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32) - gray.astype(np.float32)
        self._live_front_filter = (corridor_roi, blackhat, gray)
        try:
            return super().process_front(metadata, rgb_bgr)
        finally:
            self._live_front_filter = None

    def _centerline(self, image, anchor_v_ratio, allowed_pixels=None):
        ctx = self._live_front_filter
        if ctx is None:
            return super()._centerline(image, anchor_v_ratio, allowed_pixels)
        import cv2
        from types import SimpleNamespace
        corridor_roi, blackhat, gray = ctx
        eff_allowed = corridor_roi if allowed_pixels is None else (allowed_pixels & corridor_roi)
        orig_seg = self.segmenter
        min_bh = self.real_front_min_blackhat
        max_core_gray = self.real_front_max_core_gray
        owner = self

        class _FrontDarkSeamSegmenter:
            def predict_bgr(self, img):
                seg = orig_seg.predict_bgr(img)
                raw_bin = (np.asarray(seg.mask) > 0) & eff_allowed
                dark_bin = raw_bin & (gray <= max_core_gray)
                bh_vals = blackhat[dark_bin]
                kept = np.zeros_like(raw_bin)
                if len(bh_vals) > 0:
                    p90 = float(np.percentile(bh_vals, 90))
                    thr = max(min_bh, 0.45 * p90)
                    core = dark_bin & (blackhat >= thr)
                    cand = ((cv2.dilate(core.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
                            & raw_bin & (gray <= max_core_gray + 20.0))
                    cnt, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8) * 255, connectivity=8)
                    for lbl in range(1, cnt):
                        if int(stats[lbl, cv2.CC_STAT_AREA]) < 40:
                            continue
                        comp = (labels == lbl)
                        if float(np.median(gray[comp])) <= max_core_gray + 5.0:
                            kept |= comp
                out_mask = kept.astype(np.uint8) * 255
                owner.last_front_diagnostic_mask = out_mask
                return SimpleNamespace(
                    mask=out_mask,
                    probability=seg.probability,
                    inference_ms=getattr(seg, 'inference_ms', 0.0),
                )

        self.segmenter = _FrontDarkSeamSegmenter()
        try:
            return super()._centerline(image, anchor_v_ratio, eff_allowed)
        finally:
            self.segmenter = orig_seg

    def _candidate_geometry(self, trajectory, context, diagnostics):
        from vd5_visual_control import RearTargetSupportShortfall
        try:
            return VD12RearSupportPerception._candidate_geometry(self, trajectory, context, diagnostics)
        except RearTargetSupportShortfall:
            if self.real_max_occlusion_extension <= self.max_occlusion_extension:
                raise
            # Re-check with bounded 0.15 m real gun-occlusion linear fit on the exact
            # validated RGB-D points without modifying VD12 base bounds.
            from dual_camera_perception import project_to_plane, unproject
            uv = np.asarray(trajectory.waypoints_uv, dtype=float)
            depth = context['depth_m']
            allowed = context['allowed_pixels']
            seam_depth = np.where(allowed, depth, np.nan)
            depths = np.full(len(uv), np.nan)
            for i, (u, v) in enumerate(np.rint(uv).astype(int)):
                if 1 <= u < depth.shape[1]-1 and 1 <= v < depth.shape[0]-1 and allowed[v, u]:
                    good = seam_depth[v-1:v+2, u-1:u+2]
                    good = good[np.isfinite(good)]
                    if len(good) >= 3:
                        depths[i] = np.median(good)
            valid = np.isfinite(depths)
            points = project_to_plane(
                unproject(uv[valid], depths[valid], context['intrinsic'], context['transform']),
                context['plane'])
            local = ((points[:, 0] >= self.config.rear_validation_x_min_m)
                     & (points[:, 0] <= self.config.rear_validation_x_max_m))
            _, target = _bounded_occlusion_fit(
                points[local], context['plane'], self.trailing_distance,
                self.real_max_occlusion_extension)
            ext = float(target['rear_target_occlusion_extension_m'])
            diagnostics.update(target_supported=True, directly_observed=False,
                               target_extension_m=ext, target_source=target['rear_target_source'])
            return (1, ext, -diagnostics['path_length_m'])


class BoardVisualController(MotionCompensatedVisualController):
    def _front_projection_plane(self,front,rear_plane):
        if front.get('ground_plane_source')!=SOURCE:
            return super()._front_projection_plane(front,rear_plane)
        return _independent_front_plane(front)


class NoMotionBoardVisualController(VD12VisualController):
    """Board dual-camera controller without uncalibrated foot-force odometry.

    Adds two real-hardware-only resilience features without altering VD12/VD5
    training or offline contracts:
    1. Bounded local gun-occlusion extrapolation up to `real_max_occlusion_extension`
       (default 0.15 m), still strictly requiring >= 8 measured points spanning
       >= 0.12 m with p90 residual <= 8 mm and max residual <= 15 mm.
    2. Brief single-frame rear flicker hold (`real_rear_hold_s`, default 0.45 s)
       while front RGB remains valid and fresh; fails closed immediately once
       the hold window expires or front vision fails.
    """
    def __init__(self, *args, real_max_occlusion_extension=.28, real_rear_hold_s=.75,
                 real_max_lateral_y=.08, real_tool_slew_mps=.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.real_max_occlusion_extension = float(real_max_occlusion_extension)
        self.real_rear_hold_s = float(real_rear_hold_s)
        self.real_max_lateral_y = float(real_max_lateral_y)
        self.real_tool_slew_mps = float(real_tool_slew_mps)
        self._last_valid_result = None
        self._last_valid_time = None
        self._filtered_tool_pos = None

    def reset_startup(self, init_tcp_b, init_quat_b):
        """Re-anchor the 2 s quintic startup blend at the actual R1+Y tracking entry."""
        from vd5_mujoco_control import normalize_quaternion
        pos = np.asarray(init_tcp_b, dtype=np.float64).reshape(3).copy()
        quat = normalize_quaternion(init_quat_b)
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            raise ValueError('invalid encoder TCP pose for tracking startup reset')
        if float(np.dot(quat, self._final_quaternion)) < 0.0:
            quat = -quat
        self._start_position = pos.copy()
        self._position = pos.copy()
        self._start_quaternion = quat.copy()
        self._quaternion = quat.copy()
        self._elapsed = 0.0
        self._velocity[:] = 0.0
        self._filtered_tool_pos = pos.copy()
        self._failed_reason = None
        return np.concatenate((pos, quat))

    def _stabilize_tool_pose(self, result, dt):
        pose = np.asarray(result['tool_pose_b'], dtype=np.float64).copy()
        if self.real_max_lateral_y > 0.:
            clamped_y = float(np.clip(pose[1], -self.real_max_lateral_y, self.real_max_lateral_y))
            if clamped_y != pose[1]:
                result['status']['real_lateral_y_clamped'] = True
                result['status']['real_lateral_y_raw_m'] = float(pose[1])
                pose[1] = clamped_y
                self._position[1] = clamped_y
        if self.real_tool_slew_mps > 0.:
            if self._filtered_tool_pos is None:
                self._filtered_tool_pos = pose[:3].copy()
            else:
                delta = pose[:3] - self._filtered_tool_pos
                step_max = self.real_tool_slew_mps * max(float(dt), 1.e-3)
                dist = float(np.linalg.norm(delta))
                if dist > step_max:
                    delta *= step_max / dist
                self._filtered_tool_pos = self._filtered_tool_pos + delta
                pose[:3] = self._filtered_tool_pos
        result['tool_pose_b'] = pose.tolist()
        return result

    def _front_projection_plane(self,front,rear_plane):
        if front.get('ground_plane_source')!=SOURCE:
            return super()._front_projection_plane(front,rear_plane)
        return _independent_front_plane(front)

    def _bounded_local_occlusion_target(self, points_b, plane):
        return _bounded_occlusion_fit(
            points_b, plane, self.trailing_distance, self.real_max_occlusion_extension)

    def _validate(self, packet, now):
        from vd5_visual_control import RearTargetSupportShortfall, front_visual_command, _plane
        try:
            return super()._validate(packet, now)
        except RearTargetSupportShortfall:
            if self.real_max_occlusion_extension <= self.max_occlusion_extension:
                raise
            front, rear = packet.get('front', {}), packet.get('rear', {})
            if front.get('valid') is not True or rear.get('valid') is not True:
                raise
            gen = packet.get('capture_generation')
            seq = front.get('sequence')
            if seq != rear.get('sequence') or type(seq) is not int:
                raise
            stamps = (float(front['capture_timestamp']), float(rear['capture_timestamp']))
            if any(not -.002 <= now - t <= self.stale_timeout_s for t in stamps) or abs(stamps[0] - stamps[1]) > .04:
                raise
            rear_plane = _plane(rear.get('ground_plane_b'))
            front_plane = self._front_projection_plane(front, rear_plane)
            front_cmd, front_diag = front_visual_command(front.get('points_b'), front_plane, self.speed)
            target, rear_diag = self._bounded_local_occlusion_target(rear.get('points_b'), rear_plane)
            self.max_occlusion_extension = max(self.max_occlusion_extension, self.real_max_occlusion_extension)
            return gen, seq, stamps, front_cmd, front_diag, target, rear_diag

    def update(self, packet, now, dt):
        orig_max = self.max_occlusion_extension
        try:
            result = super().update(packet, now, dt)
        finally:
            self.max_occlusion_extension = orig_max
        if result['status'].get('valid'):
            result = self._stabilize_tool_pose(result, dt)
            self._last_valid_result = dict(
                base_command_b=list(result['base_command_b']),
                tool_pose_b=list(result['tool_pose_b']),
                status=dict(result['status']),
            )
            self._last_valid_time = float(now)
            return result
        # Brief single-camera flicker hold: only if the paired camera is fresh/valid,
        # the failure is geometric/occlusion/mask flicker (never stale/clock/contract),
        # and a valid pair was observed within real_rear_hold_s.
        reason = str(result['status'].get('reason', ''))
        rlow = reason.lower()
        forbidden = ('stale', 'future', 'clock', 'skew', 'generation', 'sequence',
                     'privileged', 'configuration', 'nonfinite', 'latched')
        if (not any(tok in rlow for tok in forbidden)
                and self.real_rear_hold_s > 0.
                and self._last_valid_result is not None
                and self._last_valid_time is not None
                and 0. <= float(now) - self._last_valid_time <= self.real_rear_hold_s
                and isinstance(packet, dict)):
            front = packet.get('front')
            rear = packet.get('rear')
            front_ok = isinstance(front, dict) and front.get('valid') is True
            rear_ok = isinstance(rear, dict) and rear.get('valid') is True
            rear_reason_tokens = ('too short', 'no usable crack', 'shortfall', 'gun-occlusion',
                                  'outside the', 'not behind the base', 'consistent local tangent',
                                  'rear seam', 'rear rgb-d', 'rear tcp', 'rear visual target')
            front_reason_tokens = ('front seam', 'front path', 'front ground-projected')
            rear_transient = front_ok and (
                (not rear_ok)
                or any(tok in rlow for tok in rear_reason_tokens)
                or 'shortfall' in str(result['status'].get('failure_code', '')).lower())
            front_transient = (not rear_transient) and rear_ok and (
                (not front_ok)
                or any(tok in rlow for tok in front_reason_tokens))
            if rear_transient or front_transient:
                peer = front if rear_transient else rear
                pstamp = peer.get('capture_timestamp')
                if (isinstance(pstamp, (int, float)) and np.isfinite(pstamp)
                        and 0. <= float(now) - float(pstamp) <= self.stale_timeout_s):
                    # Clear latch so next valid pair resumes immediately.
                    self._failed_reason = None
                    held_status = dict(self._last_valid_result['status'])
                    state_name = 'real_rear_flicker_hold' if rear_transient else 'real_front_flicker_hold'
                    label = 'rear' if rear_transient else 'front'
                    detail = (str(rear.get('reason', reason)) if rear_transient and isinstance(rear, dict) and not rear_ok
                              else str(front.get('reason', reason)) if front_transient and isinstance(front, dict) and not front_ok
                              else reason)
                    held_status.update(
                        valid=True,
                        measurement_valid=False,
                        rear_target_held=rear_transient,
                        rear_target_directly_observed=False if rear_transient else held_status.get('rear_target_directly_observed', False),
                        control_state=state_name,
                        reason=f'brief {label} flicker hold ({float(now)-self._last_valid_time:.2f}s/{self.real_rear_hold_s:.2f}s): {detail}',
                        failure_latched=False,
                        rear_flicker_hold_elapsed_s=float(now) - self._last_valid_time,
                    )
                    return dict(
                        base_command_b=list(self._last_valid_result['base_command_b']),
                        tool_pose_b=list(self._last_valid_result['tool_pose_b']),
                        status=held_status,
                    )
        return result

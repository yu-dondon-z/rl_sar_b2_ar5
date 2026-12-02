"""7-DOF encoder-only gun self-exclusion mask and paired frame publisher for VE1 (B2 + ROKAE AR5).

Uses only capture-time 7-DOF AR5 arm encoders and fixed URDF rod/clamp geometry;
never accesses simulator world pose, road coordinates, or privileged scene truth.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from vd12_gun_mask import clip_convex_vertices
from vd5_gun_mask import origin as _urdf_origin, rotation as _axis_rotation
from vd1_frames import FRAME_SCHEMA, VD1FramePublisher, _atomic_image, _atomic_json, _finite

VE1_ARM_JOINT_NAMES = [f'joint{i}' for i in range(1, 8)]


def _box_corners(size_xyz: np.ndarray) -> np.ndarray:
    hx, hy, hz = 0.5 * np.asarray(size_xyz, dtype=np.float64)
    return np.array(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )


class VE1NearClippedEncoderGunMask:
    """Near-plane-clipped convex silhouette of VE1's 1.1 m hollow rod + clamp on ar5_link7."""

    joint_names = list(VE1_ARM_JOINT_NAMES)

    def __init__(self, urdf_path: str | Path, margin_px: int = 8, near_m: float = 0.08):
        self.margin_px = int(margin_px)
        self.near_m = float(near_m)
        if not np.isfinite(self.near_m) or self.near_m <= 0.0:
            raise ValueError('VE1 gun mask near plane must be finite and positive')
        path = Path(urdf_path).resolve()
        robot = ET.parse(str(path)).getroot()
        parents = {j.find('child').get('link'): j for j in robot.findall('joint')}
        chain, child = [], 'ar5_link7'
        while child != 'base_link':
            if child not in parents or len(chain) > len(parents):
                raise ValueError('ar5_link7 has no URDF chain to base_link')
            joint = parents[child]
            name = joint.get('name')
            index = self.joint_names.index(name) if name in self.joint_names else None
            if index is None and joint.get('type') != 'fixed':
                raise ValueError('Unexpected moving joint in VE1 gun chain: ' + str(name))
            axis_el = joint.find('axis')
            axis = np.fromstring('1 0 0' if axis_el is None else axis_el.get('xyz', '1 0 0'), sep=' ')
            chain.append((*_urdf_origin(joint), axis, index))
            child = joint.find('parent').get('link')
        self.chain = chain[::-1]

        link7 = robot.find("link[@name='ar5_link7']")
        if link7 is None:
            raise ValueError('VE1 URDF missing ar5_link7')
        vertices = []
        for visual in link7.findall('visual'):
            vname = visual.get('name', '')
            mesh = visual.find('geometry/mesh')
            box = visual.find('geometry/box')
            if mesh is not None and ('gun' in mesh.get('filename', '') or 'tube' in mesh.get('filename', '') or 'rod' in vname):
                raw = (path.parent / mesh.get('filename')).read_bytes()
                count = int.from_bytes(raw[80:84], 'little')
                if len(raw) != 84 + 50 * count:
                    raise ValueError('VE1 gun self-mask needs a binary STL mesh')
                dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
                pts = np.frombuffer(raw, dtype=dtype, count=count, offset=84)['vertices'].reshape(-1, 3)
                scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                pos, mat = _urdf_origin(visual)
                vertices.append((pts * scale) @ mat.T + pos)
            elif box is not None and 'clamp' in vname:
                size = np.fromstring(box.get('size', '0 0 0'), sep=' ')
                pos, mat = _urdf_origin(visual)
                vertices.append(_box_corners(size) @ mat.T + pos)
        if not vertices:
            raise ValueError('VE1 URDF contains no installed rod/clamp visual on ar5_link7')
        self.vertices = np.unique(np.vstack(vertices), axis=0)

    def link_pose(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('VE1 gun self-mask requires 7 finite measured arm joint angles')
        position, matrix = np.zeros(3), np.eye(3)
        for offset, fixed, axis, index in self.chain:
            position = position + matrix @ offset
            matrix = matrix @ fixed
            if index is not None:
                matrix = matrix @ _axis_rotation(axis, q[index])
        return position, matrix

    def project(self, metadata, intrinsic, camera_to_base, shape):
        if metadata.get('arm_joint_names') != self.joint_names:
            raise ValueError('VE1 gun self-mask requires capture-time 7-DOF arm joint order')
        timestamp = float(metadata.get('arm_encoder_timestamp', float('nan')))
        capture = float(metadata.get('capture_timestamp', float('nan')))
        if not np.isfinite((timestamp, capture)).all() or abs(timestamp - capture) > 0.04:
            raise ValueError('VE1 gun self-mask encoder sample missing or differs from image by >40 ms')
        position, matrix = self.link_pose(metadata.get('arm_joint_positions_rad'))
        points_b = self.vertices @ matrix.T + position
        points_c = (points_b - camera_to_base[:3, 3]) @ camera_to_base[:3, :3]
        points_c = clip_convex_vertices(points_c, self.near_m)
        mask = np.zeros(shape, np.uint8)
        contour = []
        if len(points_c) >= 3:
            rays = points_c @ intrinsic.T
            uv = rays[:, :2] / rays[:, 2:3]
            uv = np.rint(np.clip(uv, -100000, 100000)).astype(np.int32)
            hull = cv2.convexHull(uv)
            cv2.fillConvexPoly(mask, hull, 255)
            if self.margin_px > 0:
                diameter = 2 * self.margin_px + 1
                mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.5, True).reshape(-1, 2).tolist()
        return mask > 0, dict(
            gun_self_mask_source='capture_7dof_ar5_encoders_and_fixed_urdf_rod_mesh',
            gun_self_mask_margin_px=self.margin_px,
            gun_self_mask_area_ratio=float(np.mean(mask > 0)),
            gun_self_mask_near_plane_clipped=True,
            gun_self_mask_near_plane_m=self.near_m,
            gun_exclusion_contour_uv=contour,
        )


class VE1FramePublisher(VD1FramePublisher):
    """Pose-free paired RGB/RGB-D frame publisher carrying 7-DOF AR5 capture-time encoders."""

    def publish(
        self,
        front_rgb,
        rear_rgb,
        rear_depth_m,
        *,
        front_frame,
        rear_frame,
        capture_timestamp,
        sim_time_s,
        front_gravity_b=None,
        rear_arm_joint_positions=None,
    ):
        if any(type(frame) is not int or frame < 0 for frame in (front_frame, rear_frame)):
            raise ValueError('renderer frame counters must be nonnegative integers')
        if front_frame <= self._last_frames[0] or rear_frame <= self._last_frames[1]:
            return False
        capture_timestamp, sim_time_s = float(capture_timestamp), float(sim_time_s)
        if (not math.isfinite(capture_timestamp) or not math.isfinite(sim_time_s)
                or sim_time_s < 0.0 or capture_timestamp < 0.0):
            raise ValueError('camera clocks must be finite and nonnegative')
        if self._last_timestamp is not None and capture_timestamp < self._last_timestamp:
            raise ValueError('camera capture clock moved backwards')
        if front_gravity_b is not None:
            front_gravity_b = _finite(front_gravity_b, (3,))
            if not 0.9 <= np.linalg.norm(front_gravity_b) <= 1.1:
                raise ValueError('front IMU gravity must be a unit vector')
        if rear_arm_joint_positions is not None:
            rear_arm_joint_positions = _finite(rear_arm_joint_positions, (7,))
        images = {}
        for name, image in (('front', front_rgb), ('rear', rear_rgb)):
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
                raise ValueError('camera RGB must be a nonempty HxWx3 uint8 RGB array')
            images[name] = image
        depth = np.asarray(rear_depth_m, dtype=np.float64)
        if depth.shape != images['rear'].shape[:2]:
            raise ValueError('rear depth must be aligned to rear RGB')
        millimetres = np.zeros(depth.shape, dtype=np.uint16)
        measured = np.isfinite(depth) & (depth > 0.0)
        millimetres[measured] = np.rint(np.clip(depth[measured] * 1000.0, 0.0, 65535.0)).astype(np.uint16)
        sequence, slot = self._sequence, self._sequence % self.slots
        captures = {}
        for stream, frame, calibration in (
            ('front', front_frame, self.front_calibration),
            ('rear', rear_frame, self.rear_calibration),
        ):
            directory = self.exchange / stream
            rgb_name = f'rgb_slot_{slot}.png'
            _atomic_image(directory / rgb_name, cv2.cvtColor(images[stream], cv2.COLOR_RGB2BGR))
            metadata = {
                'schema': FRAME_SCHEMA,
                'frame_id': 'b2_base',
                'stream': stream,
                'camera_name': 'front_rgb' if stream == 'front' else 'rear_d435i',
                'sequence': sequence,
                'camera_frame': frame,
                'capture_generation': self.generation,
                'capture_timestamp': capture_timestamp,
                'capture_timestamp_basis': 'host_receive_monotonic',
                'capture_sim_time_s': sim_time_s,
                'timestamp_ns': time.time_ns(),
                'rgb_file': rgb_name,
                'image_size': [int(images[stream].shape[1]), int(images[stream].shape[0])],
                'intrinsic_matrix': calibration['intrinsic_matrix'],
                'camera_to_base': {
                    'position': calibration['position'],
                    'quaternion_wxyz': calibration['quaternion_wxyz'],
                },
            }
            if stream == 'rear':
                depth_name = f'depth_slot_{slot}_mm.png'
                _atomic_image(directory / depth_name, millimetres)
                metadata.update(
                    depth_file=depth_name,
                    depth_unit_m=0.001,
                    depth_aligned_to_rgb=True,
                    **self.marker_calibration,
                )
                if rear_arm_joint_positions is not None:
                    metadata.update(
                        arm_joint_positions_rad=rear_arm_joint_positions.tolist(),
                        arm_joint_names=list(VE1_ARM_JOINT_NAMES),
                        arm_encoder_timestamp=capture_timestamp,
                    )
            elif front_gravity_b is not None:
                metadata['imu_gravity_b'] = front_gravity_b.tolist()
            captures[stream] = metadata
        for stream, metadata in captures.items():
            directory = self.exchange / stream
            _atomic_json(directory / f'frame_slot_{slot}.json', metadata)
            _atomic_json(directory / 'latest_frame.json', metadata)
        self._captures[sequence] = {
            'generation': self.generation,
            'front_timestamp': captures['front']['capture_timestamp'],
            'rear_timestamp': captures['rear']['capture_timestamp'],
        }
        while len(self._captures) > 128:
            self._captures.popitem(last=False)
        self._last_frames = (front_frame, rear_frame)
        self._last_timestamp = capture_timestamp
        self._sequence += 1
        return True


def ve1_extract_centerline(mask, config=None, anchor_uv=None):
    """VE1 centerline extractor fixing upstream 1-endpoint Zhang-Suen boundary loop bug.

    Upstream `_ordered_primary_path` falls back to all skeleton pixels only when
    `len(endpoints) == 0`, missing `len(endpoints) == 1` (e.g. one end of a thick
    seam ending in a tiny 3-pixel degree>=2 triangle at the image border). When
    `len(endpoints) == 1`, keep that true endpoint as `start` and search `end`
    over all reachable skeleton nodes. For `len(endpoints) >= 2`, behavior is
    identical to upstream `extract_centerline`.
    """
    from crack_trajectory.centerline import (
        CenterlineConfig,
        CenterlineResult,
        _build_graph,
        _resample_path,
        _select_component,
        _shortest_paths,
        _smooth_path,
        clean_binary_mask,
        thin_zhang_suen,
    )

    config = config or CenterlineConfig()
    cleaned = clean_binary_mask(mask, config)
    skeleton = thin_zhang_suen(cleaned, config.max_thinning_iterations)
    component = _select_component(skeleton, anchor_uv)
    coords, adjacency = _build_graph(component)
    if len(coords) < 2:
        raise RuntimeError('No usable crack centerline was found after mask cleanup')
    endpoints = [i for i, nbrs in enumerate(adjacency) if len(nbrs) <= 1]
    start_candidates = endpoints if endpoints else list(range(len(coords)))
    if anchor_uv is None:
        start = max(start_candidates, key=lambda idx: (int(coords[idx, 0]), -int(coords[idx, 1])))
    else:
        au, av = anchor_uv
        start = min(
            start_candidates,
            key=lambda idx: (float(coords[idx, 1]) - au) ** 2 + (float(coords[idx, 0]) - av) ** 2,
        )
    distances, previous = _shortest_paths(adjacency, start)
    end_candidates = endpoints if len(endpoints) >= 2 else list(range(len(coords)))
    reachable = [idx for idx in end_candidates if np.isfinite(distances[idx])]
    if not reachable:
        raise RuntimeError('No usable crack centerline was found after mask cleanup')
    end = max(reachable, key=lambda idx: distances[idx])
    path_indices = []
    node = end
    while node >= 0:
        path_indices.append(node)
        if node == start:
            break
        node = int(previous[node])
    path_indices.reverse()
    ordered = coords[path_indices].astype(np.float32)[:, [1, 0]]
    if len(ordered) < 2:
        raise RuntimeError('No usable crack centerline was found after mask cleanup')
    smoothed = _smooth_path(ordered, config.smooth_window)
    waypoints, path_length = _resample_path(smoothed, config.waypoint_spacing_px)
    return CenterlineResult(cleaned, skeleton, ordered, waypoints, path_length)


def make_ve1_perception(*args, **kwargs):
    """Instantiate VD14RearEvidencePerception with VE1's 1-endpoint centerline fix (zero edits to VD files)."""
    from vd14_visual_rear import VD14RearEvidencePerception

    class VE1RearEvidencePerception(VD14RearEvidencePerception):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._original_extract = ve1_extract_centerline

    return VE1RearEvidencePerception(*args, **kwargs)

"""CPU unit tests for VE1 (B2 + ROKAE AR5 19-DOF) MuJoCo pure-vision deployment."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'vision'))

from ve1_gun_mask import VE1FramePublisher, VE1NearClippedEncoderGunMask
from ve1_mujoco_contract import (
    VE1GunGeometryGuard,
    VE1MujocoAdapter,
    VE1_ARM_INDICES,
    VE1_DEFAULT_Q19,
    build_ve1_actor_observation,
    ve1_encoder_tcp_pose,
    ve1_processed_joint_target,
)
from ve1_mujoco_scene import (
    VE1_ACTOR_JOINT_NAMES,
    VE1_URDF_PATH,
    build_ve1_scene,
    validate_ve1_model,
    ve1_tape_profile,
)
from vd5_camera_geometry import measured_camera_calibration


def test_ve1_scene_adapter_fk_and_guard():
    stations, prof = ve1_tape_profile(1.0, seed=42)
    assert len(prof['peak_abs_curvatures_per_m']) == 4
    assert max(prof['peak_abs_curvatures_per_m']) <= 1.0
    with tempfile.TemporaryDirectory(prefix='test_ve1_mj_', dir='/dev/shm') as tmp:
        xml = build_ve1_scene(1.0, tmp, tape_stations=stations)
        model = mujoco.MjModel.from_xml_path(str(xml))
        audit = validate_ve1_model(model)
        assert audit['status'] == 'passed'
        assert (audit['nq'], audit['nv'], audit['nu']) == (26, 25, 19)

        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('ve1_default').id)
        adapter = VE1MujocoAdapter(model, physx_implicit_position=True)
        qids = model.jnt_qposadr[adapter.joint_ids19]
        data.qpos[2] = 0.530
        data.qpos[qids] = VE1_DEFAULT_Q19
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        # Verify pure-NumPy 7-DOF FK matches MuJoCo tool_tcp site to 1e-6 m
        fk_p, fk_q = ve1_encoder_tcp_pose(VE1_DEFAULT_Q19[VE1_ARM_INDICES])
        base = model.body('base_link').id
        tcp = model.site('tool_tcp').id
        mj_p = data.xmat[base].reshape(3, 3).T @ (data.site_xpos[tcp] - data.xpos[base])
        np.testing.assert_allclose(fk_p, mj_p, atol=1e-6)
        assert abs(np.linalg.norm(fk_q) - 1.0) < 1e-6

        # Verify locked J3 (idx 14) and J5 (idx 16) have strictly zero action scale
        action = np.ones(19, dtype=np.float64) * 2.0
        target = ve1_processed_joint_target(VE1_DEFAULT_Q19, action)
        assert target[VE1_ACTOR_JOINT_NAMES.index('joint3')] == 0.0
        assert target[VE1_ACTOR_JOINT_NAMES.index('joint5')] == 0.0
        assert np.isclose(target[0], VE1_DEFAULT_Q19[0] + 0.5)

        # Verify 73-dim actor observation layout
        sensor = adapter.read_proprioception(data)
        obs = build_ve1_actor_observation([0.2, 0.0, 0.0], np.concatenate((fk_p, fk_q)), sensor, VE1_DEFAULT_Q19, np.zeros(19))
        assert obs.shape == (73,) and obs.dtype == np.float32 and np.isfinite(obs).all()

        # Verify analytical whole-rod clearance guard passes at nominal pose
        guard = VE1GunGeometryGuard(model)
        g = guard.evaluate(data)
        assert g['input_valid'] is True
        assert g['conservative_keepout_violated'] is False
        assert g['minimum_clearance_lower_bound_m'] > 0.015


def test_ve1_7dof_gun_mask_and_publisher():
    cameras = measured_camera_calibration()
    cal = {
        k: dict(
            position=cameras[k]['position_b'],
            quaternion_wxyz=cameras[k]['quaternion_ros_wxyz'],
            intrinsic_matrix=cameras[k]['intrinsic_matrix'],
        )
        for k in ('front_rgb', 'rear_d435i')
    }
    masker = VE1NearClippedEncoderGunMask(VE1_URDF_PATH, margin_px=8, near_m=0.07)
    with tempfile.TemporaryDirectory(prefix='test_ve1_pub_', dir='/dev/shm') as tmp:
        pub = VE1FramePublisher(tmp, cal['front_rgb'], cal['rear_d435i'], None)
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 1.0, dtype=np.float64)
        ok = pub.publish(
            rgb, rgb, depth,
            front_frame=0, rear_frame=0, capture_timestamp=1.0, sim_time_s=0.0,
            rear_arm_joint_positions=VE1_DEFAULT_Q19[VE1_ARM_INDICES],
        )
        assert ok is True
        meta = json.loads((Path(tmp) / 'rear/latest_frame.json').read_text())
        assert meta['arm_joint_names'] == [f'joint{i}' for i in range(1, 8)]
        assert len(meta['arm_joint_positions_rad']) == 7
        cam_to_base = np.eye(4)
        from vd1_mujoco_scene import quaternion_matrix
        cam_to_base[:3, :3] = quaternion_matrix(cameras['rear_d435i']['quaternion_ros_wxyz'])
        cam_to_base[:3, 3] = cameras['rear_d435i']['position_b']
        mask, diag = masker.project(meta, np.asarray(cameras['rear_d435i']['intrinsic_matrix']), cam_to_base, (480, 640))
        assert mask.shape == (480, 640) and mask.dtype == bool
        assert diag['gun_self_mask_near_plane_clipped'] is True
        # At lowered working posture (rod descending into rear D435i FOV), mask must cover the rod silhouette.
        lowered_meta = dict(meta, arm_joint_positions_rad=[0.0, 0.4, 0.0, 2.15, 0.0, 0.1, 0.0])
        mask_low, diag_low = masker.project(
            lowered_meta, np.asarray(cameras['rear_d435i']['intrinsic_matrix']), cam_to_base, (480, 640)
        )
        assert mask_low.shape == (480, 640) and diag_low['gun_self_mask_area_ratio'] > 0.0


def test_ve1_lifecycle_stand_unfold_stow_prone():
    from vd1_mujoco_velocity_impulse import VelocityImpulseConstraints
    from ve1_lifecycle import (
        FIXED_KD,
        FIXED_KP,
        STAND_KD,
        STAND_KP,
        VE1_PRE_STAND_Q19,
        VE1_PRONE_Q19,
        VE1_STAND_STAGE_Q19,
        VE1_STAND_STOWED_Q19,
        VE1Lifecycle,
    )

    with tempfile.TemporaryDirectory(prefix='test_ve1_life_', dir='/dev/shm') as tmp:
        tmp_path = Path(tmp)
        xml = build_ve1_scene(0.5, tmp_path)
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        adapter = VE1MujocoAdapter(model, physx_implicit_position=True)
        constraint = VelocityImpulseConstraints(model, adapter.joint_ids19, adapter.velocity_limit19)
        life = VE1Lifecycle(model, data, adapter, constraint, tmp_path)

        # 1. Stand up and unfold arm to matched ~540 mm staging pose
        life.prepare(keys=None)
        base_z_stand = float(data.xpos[model.body('base_link').id, 2])
        assert 0.51 <= base_z_stand <= 0.58, f'Unexpected standing base height: {base_z_stand}'
        for phase in ('prone', 'pre_stand', 'standing_up', 'stand_settle', 'arm_prepare'):
            assert phase in life.stats, f'Missing phase {phase}'
            assert life.stats[phase]['min_body_m'] >= 0.005
            assert life.stats[phase]['min_floor_m'] >= 0.002

        # 1b. Torque-continuous pre-policy Kp ramp (450/675 -> 160) must keep height steady (<5 mm sag)
        life.prepare_policy_handoff(duration_s=0.40)
        base_z_handoff = float(data.xpos[model.body('base_link').id, 2])
        assert abs(base_z_handoff - base_z_stand) < 0.010, f'Handoff sag too large: {base_z_stand} -> {base_z_handoff}'
        assert 'policy_handoff' in life.stats

        # 2. Stow arm and lie back down to prone
        life._move_smooth('arm_stow', VE1_STAND_STOWED_Q19, 2.5, end_kp=STAND_KP, end_kd=STAND_KD, arm_grav_start=0.5, arm_grav_end=1.0)
        life._move_smooth('lowering_pre', VE1_PRE_STAND_Q19, 1.8, end_kp=FIXED_KP, end_kd=FIXED_KD, arm_grav_start=1.0, arm_grav_end=1.0)
        life._move_smooth('lowering_prone', VE1_PRONE_Q19, 1.8, end_kp=FIXED_KP, end_kd=FIXED_KD, arm_grav_start=1.0, arm_grav_end=1.0)
        life.save()
        assert (tmp_path / 'lifecycle.json').is_file()
        base_z_prone = float(data.xpos[model.body('base_link').id, 2])
        assert 0.06 <= base_z_prone <= 0.10, f'Unexpected prone base height: {base_z_prone}'
        for phase in ('arm_stow', 'lowering_pre', 'lowering_prone'):
            assert life.stats[phase]['min_body_m'] >= 0.005
            assert life.stats[phase]['min_floor_m'] >= 0.002


def test_ve1_single_endpoint_skeleton_fix():
    """Regression test: 1-endpoint Zhang-Suen boundary triangle must still extract full centerline."""
    sys.path.insert(0, str(SCRIPTS / 'vision/rhacracknet'))
    from crack_trajectory.centerline import CenterlineConfig
    from ve1_gun_mask import ve1_extract_centerline

    # Construct a vertical seam ending in a small closed 3-pixel loop at the bottom -> exactly 1 endpoint.
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[30:170, 99:102] = 255
    mask[168:173, 96:105] = 255  # wider foot pad that induces a small bottom loop after thinning
    cfg = CenterlineConfig(min_component_area=40, morphology_kernel=0, waypoint_spacing_px=6.0)
    res = ve1_extract_centerline(mask, cfg, anchor_uv=(100.0, 120.0))
    assert len(res.ordered_path_uv) >= 100
    assert res.path_length_px >= 120.0
    # Directly test a 1-endpoint pure 1-px skeleton graph (top endpoint + bottom 3-node triangle)
    skel_mask = np.zeros((160, 160), dtype=np.uint8)
    skel_mask[20:140, 80] = 255
    skel_mask[140, 79] = 255
    skel_mask[140, 81] = 255
    skel_mask[141, 80] = 255  # creates triangle/cycle at bottom so only (20, 80) has degree 1
    cfg_raw = CenterlineConfig(min_component_area=10, morphology_kernel=0, waypoint_spacing_px=6.0)
    res2 = ve1_extract_centerline(skel_mask, cfg_raw, anchor_uv=(80.0, 100.0))
    assert len(res2.ordered_path_uv) >= 115, f'Expected full skeleton path, got {len(res2.ordered_path_uv)}'

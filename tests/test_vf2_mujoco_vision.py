"""CPU & MuJoCo unit tests for VF2 (B2 + ROKAE AR5 19-DOF, 74-D PI closed-loop) deployment."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'vision'))

import play_vd12_mujoco as checked
from ve1_mujoco_scene import (
    VE1_ACTOR_JOINT_NAMES,
    build_ve1_scene,
    validate_ve1_model,
    ve1_tape_profile,
)
from vf2_mujoco_contract import (
    VE1GunGeometryGuard,
    VE1MujocoAdapter,
    VE1_ARM_INDICES,
    VE1_DEFAULT_Q19,
    VF2ClosedLoopObserver,
    VF2_DEFAULT_CHECKPOINT,
    VF2_OBS_DIM,
    VF2_STAGE4_REAR_FOV_CHECKPOINT,
    build_vf2_actor_observation,
    export_vf2_torchscript,
    fit_local_tangent_xy_h,
    gravity_to_horizontal_rotation,
    load_vf2_actor,
    validate_vf2_checkpoint,
    ve1_encoder_tcp_pose,
    ve1_processed_joint_target,
)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


def test_vf2_gravity_to_horizontal_rotation_matches_yaw_only_frame():
    """R_HB derived strictly from onboard IMU gravity_b must equal R_z(yaw)^T @ R_WB identically."""
    rng = np.random.default_rng(123)
    for _ in range(25):
        roll = float(rng.uniform(-0.4, 0.4))
        pitch = float(rng.uniform(-0.4, 0.4))
        yaw = float(rng.uniform(-math.pi, math.pi))
        r_wb = _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
        gravity_b = r_wb.T @ np.array((0.0, 0.0, -1.0))

        r_hb = gravity_to_horizontal_rotation(gravity_b)
        expected_r_hb = _rot_z(yaw).T @ r_wb
        np.testing.assert_allclose(r_hb, expected_r_hb, atol=1e-12)
        # World +Z maps to [0, 0, +1] in H regardless of roll/pitch/yaw
        np.testing.assert_allclose(r_hb @ (-gravity_b), np.array((0.0, 0.0, 1.0)), atol=1e-12)


def test_vf2_closed_loop_observer_orthogonality_clamping_and_integral():
    obs = VF2ClosedLoopObserver()
    # Seam runs at +30 deg in H through (-0.95, 0.04, -0.50).
    theta = math.radians(30.0)
    t_true = np.array((math.cos(theta), math.sin(theta)), dtype=np.float64)
    l_true = np.array((-math.sin(theta), math.cos(theta)), dtype=np.float64)

    # Apply strong base pitch (+14 deg) and roll (-11 deg) to prove complete pitch/roll decoupling.
    r_hb_true = _rot_y(math.radians(14.0)) @ _rot_x(math.radians(-11.0))
    gravity_b = r_hb_true.T @ np.array((0.0, 0.0, -1.0))

    anchor_h = np.array((-0.95, 0.04, -0.48), dtype=np.float64)
    s = np.linspace(-0.40, 0.40, 25)
    pts_h = np.column_stack((anchor_h[0] + s * t_true[0], anchor_h[1] + s * t_true[1], np.full_like(s, -0.53)))
    pts_b = pts_h @ r_hb_true  # B = R_HB^T @ H

    # Tip is shifted +0.06 m along tangent (longitudinal) and -0.03 m along left normal (3 cm right of seam),
    # and +0.02 m above working height -> signed_lat_err = +0.03 m, ez_h = -0.02 m.
    tip_h = anchor_h + np.array((0.06 * t_true[0] - 0.03 * l_true[0], 0.06 * t_true[1] - 0.03 * l_true[1], 0.02))
    target_b = r_hb_true.T @ anchor_h
    tcp_b = r_hb_true.T @ tip_h

    obs_8d, diag = obs.update(target_b, tcp_b, gravity_b, dt_s=0.02, rear_points_b=pts_b)
    assert obs_8d.shape == (8,) and obs_8d.dtype == np.float32
    assert diag['tangent_valid'] is True
    np.testing.assert_allclose(obs_8d[3:5], t_true, atol=1e-5)
    assert math.isclose(diag['signed_lat_err_m'], 0.03, abs_tol=1e-5)
    assert math.isclose(diag['ez_h_m'], -0.02, abs_tol=1e-5)
    # Strict orthogonality: horizontal error dot tangent == 0 (zero longitudinal leakage!)
    assert abs(float(np.dot(obs_8d[:2], obs_8d[3:5]))) < 1e-6
    np.testing.assert_allclose(obs_8d[:3], np.array((0.03 * l_true[0], 0.03 * l_true[1], -0.02)) * 5.0, atol=1e-5)

    # Check steady-state integral convergence and saturation clamping under huge error.
    obs.reset()
    huge_tip_h = anchor_h - np.array((0.40 * l_true[0], 0.40 * l_true[1], -0.60))
    for _ in range(400):
        obs_8d, diag = obs.update(target_b, r_hb_true.T @ huge_tip_h, gravity_b, dt_s=0.02, rear_points_b=pts_b)
    # Horizontal clamped to 0.15 m, Z clamped to -0.25 m
    assert math.isclose(float(np.linalg.norm(obs_8d[:2])), 0.15 * 5.0, abs_tol=1e-5)
    assert math.isclose(float(obs_8d[2]), -0.25 * 5.0, abs_tol=1e-5)
    # Integral clamped strictly within [-0.08, +0.08] m*s -> obs within [-0.8, +0.8]
    assert np.all(np.abs(obs_8d[5:8]) <= 0.8 + 1e-5)

    # Freeze integral during support wait must leave integral unchanged.
    frozen_before = obs.integral_ms.copy()
    obs.update(target_b, tcp_b, gravity_b, dt_s=0.02, freeze_integral=True)
    np.testing.assert_allclose(obs.integral_ms, frozen_before, atol=1e-12)

    # Reset clears integral to exact zero.
    obs.reset()
    np.testing.assert_allclose(obs.integral_ms, np.zeros(3), atol=1e-12)


def test_vf2_checkpoint_validation_torchscript_export_and_mujoco_step():
    assert VF2_DEFAULT_CHECKPOINT.is_file(), f'Missing archived VF2 checkpoint: {VF2_DEFAULT_CHECKPOINT}'
    assert VF2_STAGE4_REAR_FOV_CHECKPOINT.is_file()

    ckpt = torch.load(VF2_DEFAULT_CHECKPOINT, map_location='cpu', weights_only=False)
    agent = checked.load_yaml(VF2_DEFAULT_CHECKPOINT.parent / 'params/agent.yaml')
    saved = checked.load_yaml(VF2_DEFAULT_CHECKPOINT.parent / 'params/env.yaml')
    info = validate_vf2_checkpoint(ckpt, agent, saved)
    assert info['stage_key'] in ('track', 'track_rear_fov')
    assert info['closed_loop_obs']['policy_dim'] == 74
    assert info['closed_loop_obs']['line_error_dim'] == 8

    # Also validate Stage 4 rear-FOV specialist checkpoint
    ckpt4 = torch.load(VF2_STAGE4_REAR_FOV_CHECKPOINT, map_location='cpu', weights_only=False)
    info4 = validate_vf2_checkpoint(ckpt4, agent, saved)
    assert info4['stage_key'] == 'track_rear_fov'

    actor = load_vf2_actor(ckpt)
    with tempfile.TemporaryDirectory(prefix='test_vf2_ts_', dir='/dev/shm') as tmp:
        ts_path = export_vf2_torchscript(VF2_DEFAULT_CHECKPOINT, Path(tmp) / 'policy.pt')
        jit_actor = torch.jit.load(str(ts_path), map_location='cpu').eval()

        stations, _ = ve1_tape_profile(1.0, seed=42)
        xml = build_ve1_scene(1.0, tmp, tape_stations=stations)
        model = mujoco.MjModel.from_xml_path(str(xml))
        audit = validate_ve1_model(model)
        assert audit['status'] == 'passed'

        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('ve1_default').id)
        adapter = VE1MujocoAdapter(model, physx_implicit_position=True)
        qids = model.jnt_qposadr[adapter.joint_ids19]
        data.qpos[2] = 0.530
        data.qpos[qids] = VE1_DEFAULT_Q19
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        sensor = adapter.read_proprioception(data)
        tcp_b, _ = ve1_encoder_tcp_pose(sensor['q'][VE1_ARM_INDICES])
        vf2_obs = VF2ClosedLoopObserver()
        line_8d, _ = vf2_obs.update(tcp_b + np.array((0.0, 0.02, -0.01)), tcp_b, sensor['gravity_b'], dt_s=0.02)
        obs74 = build_vf2_actor_observation([0.2, 0.0, 0.0], line_8d, sensor, VE1_DEFAULT_Q19, np.zeros(19))
        assert obs74.shape == (VF2_OBS_DIM,) and obs74.dtype == np.float32

        with torch.inference_mode():
            act_eager = actor(torch.from_numpy(obs74).unsqueeze(0)).numpy()[0]
            act_jit = jit_actor(torch.from_numpy(obs74).unsqueeze(0)).numpy()[0]
        np.testing.assert_allclose(act_eager, act_jit, atol=1e-6)
        assert act_eager.shape == (19,) and np.isfinite(act_eager).all()

        target = ve1_processed_joint_target(VE1_DEFAULT_Q19, act_eager)
        assert target[VE1_ACTOR_JOINT_NAMES.index('joint3')] == 0.0
        assert target[VE1_ACTOR_JOINT_NAMES.index('joint5')] == 0.0

        guard = VE1GunGeometryGuard(model)
        g = guard.evaluate(data)
        assert g['input_valid'] is True and g['conservative_keepout_violated'] is False


def test_vf3_split_actor_zero_leg_leakage_and_torchscript():
    """Verify VF3 decoupled leg(66->12)/arm(74->7) loader, contract check, zero leakage, and TorchScript."""
    from vf2_mujoco_contract import (
        VF3SplitLegArmActor,
        VF3_ARM_ACTION_INDICES,
        VF3_EXPERIMENT,
        VF3_LEG_ACTION_INDICES,
        VF3_LEG_OBS_INDICES,
    )
    from ve1_mujoco_scene import ve1_urdf_manifest

    combined = VF3_LEG_ACTION_INDICES + VF3_ARM_ACTION_INDICES
    pos_by_joint = {j: p for p, j in enumerate(combined)}
    scatter = torch.tensor([pos_by_joint[j] for j in range(19)], dtype=torch.long)
    leg_idx = torch.tensor(VF3_LEG_OBS_INDICES, dtype=torch.long)

    torch.manual_seed(13)
    ref_actor = VF3SplitLegArmActor(leg_idx, scatter).eval()
    ckpt = {
        'training_experiment_name': VF3_EXPERIMENT,
        'iter': 4250,
        'model_state_dict': {f'actor.{k}': v.clone() for k, v in ref_actor.state_dict().items()},
        'vf3_stage_profile': {
            'series': 'VF3',
            'stage_key': 'track',
            'stage': 'track',
            'seam_standoff_m': 0.95,
            'max_curvature_per_m': 1.0,
            'closed_loop_obs': {
                'frame': 'gravity_aligned_yaw_only_H',
                'policy_dim': 74,
                'line_error_dim': 8,
            },
            'actor_architecture': {
                'class_name': 'AMP_SplitLegArmActorCritic',
                'leg_obs_dim': 66,
                'arm_obs_dim': 74,
                'excluded_leg_obs_slice': [3, 11],
                'leg_action_indices': list(VF3_LEG_ACTION_INDICES),
                'arm_action_indices': list(VF3_ARM_ACTION_INDICES),
            },
        },
        'vd12_geometry_profile': {'urdf_sha256': ve1_urdf_manifest()['urdf_sha256']},
    }
    agent = {
        'experiment_name': VF3_EXPERIMENT,
        'empirical_normalization': False,
        'policy': {
            'class_name': 'AMP_SplitLegArmActorCritic',
            'activation': 'elu',
            'actor_hidden_dims': [512, 256, 128],
        },
    }
    saved = {'actions': {'JointPositionAction': {'scale': {'joint[35]': 0.0}}}}

    info = validate_vf2_checkpoint(ckpt, agent, saved)
    assert info['series'] == 'VF3' and info['stage_key'] == 'track' and info['iteration'] == 4250

    loaded = load_vf2_actor(ckpt)
    with tempfile.TemporaryDirectory(prefix='test_vf3_ts_', dir='/dev/shm') as tmp:
        ckpt_file = Path(tmp) / 'model_4250.pt'
        torch.save(ckpt, ckpt_file)
        ts_path = export_vf2_torchscript(ckpt_file, Path(tmp) / 'policy_vf3.pt')
        jit_actor = torch.jit.load(str(ts_path), map_location='cpu').eval()

        obs_a = torch.randn(6, VF2_OBS_DIM, dtype=torch.float32)
        obs_b = obs_a.clone()
        obs_b[:, 3:11] += 5.0
        with torch.inference_mode():
            y_a = loaded(obs_a)
            y_b = loaded(obs_b)
            j_a = jit_actor(obs_a)
            j_b = jit_actor(obs_b)
        assert torch.allclose(y_a, j_a, atol=1e-6)
        assert torch.equal(y_a[:, list(VF3_LEG_ACTION_INDICES)], y_b[:, list(VF3_LEG_ACTION_INDICES)])
        assert torch.equal(j_a[:, list(VF3_LEG_ACTION_INDICES)], j_b[:, list(VF3_LEG_ACTION_INDICES)])
        assert (y_a[:, list(VF3_ARM_ACTION_INDICES)] - y_b[:, list(VF3_ARM_ACTION_INDICES)]).abs().max().item() > 1e-3

    # Also validate real archived VF3 TrackStop checkpoint if present.
    stop_ckpt_path = Path('/home/dong/b2_z1_VD2/releases/vf3_split_track_stop_current/model_750.pt')
    if stop_ckpt_path.is_file():
        stop_ckpt = torch.load(stop_ckpt_path, map_location='cpu', weights_only=False)
        stop_agent = checked.load_yaml(stop_ckpt_path.parent / 'params/agent.yaml')
        stop_env = checked.load_yaml(stop_ckpt_path.parent / 'params/env.yaml')
        stop_info = validate_vf2_checkpoint(stop_ckpt, stop_agent, stop_env)
        assert stop_info['series'] == 'VF3' and stop_info['stage_key'] == 'track_stop'
        stop_actor = load_vf2_actor(stop_ckpt)
        obs_c = torch.randn(4, VF2_OBS_DIM, dtype=torch.float32)
        obs_d = obs_c.clone()
        obs_d[:, 3:11] += 4.0
        with torch.inference_mode():
            assert torch.equal(
                stop_actor(obs_c)[:, list(VF3_LEG_ACTION_INDICES)],
                stop_actor(obs_d)[:, list(VF3_LEG_ACTION_INDICES)],
            )

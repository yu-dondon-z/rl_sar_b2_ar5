"""Local VD22 gait/hold comparison using training geometry, not live vision or robot IO."""
import math
from pathlib import Path

import numpy as np

import play_vd12_mujoco as legacy
from vd13_mujoco_contract import (
    MujocoGunGeometryGuard, ROBOT_VERSION, TCP_POSITION, TCP_ROTATION,
    URDF, URDF_SHA256, WORK_DISTANCE_M, evaluation, validate_model,
)

shared = legacy.shared
EXPERIMENT = 'b2_z1_vd22_staged_amp'
FORWARD_SPEED_MPS = .20
RIM_CLEARANCE_M = .035
COMMAND_MODULE = 'b2_z1.tasks.manager_based.b2_z1.mdp.commands.vd22_staged_command:'


def validate_checkpoint(checkpoint, agent, saved, profile, *, mid25=False):
    state = legacy.validate_checkpoint(checkpoint, agent, saved, profile, expected=EXPERIMENT,
        startup_profile=evaluation.STARTUP_PROFILE, work_distance=WORK_DISTANCE_M, ground_transition_steps=0)
    stage = checkpoint.get('vd22_stage_profile', {})
    expected = dict(version=2, stage='gait', modes=['hold', 'move', 'seam'], probabilities=[1., 0., 0.],
                    hold_rim_clearance_m=RIM_CLEARANCE_M, forward_speed_mps=FORWARD_SPEED_MPS,
                    max_curvature_per_m=0., seam_standoff_m=WORK_DISTANCE_M, standing_env_fraction=.20)
    if mid25:
        expected.update(stage='arm', auto='mid25', move_pct=25, probabilities=[.75,.25,0.],
                        standing_env_fraction=0., laterality_amplitude_m=[.01,.03], laterality_period_s=[5.,8.])
        speed = dict(objective='vd1_joint_xy',weight=6.,std=.2)
        if checkpoint.get('vd22_speed_profile') != speed or saved.get('vd22_speed_profile') != speed:
            raise ValueError('Expected the mid25 XY20 speed profile')
    if (stage != saved.get('vd22_stage_profile') or any(stage.get(k) != v for k, v in expected.items())
            or state.get('common_curriculum', {}).get('curve_level') != 0.
            or not checkpoint.get('vd22_source_checkpoint')):
        raise ValueError(f'Unexpected VD22 checkpoint/config for requested stage {expected["stage"]}')
    mount = evaluation.mount.mount_profile()
    if checkpoint.get('vd13_mount_profile') != mount or saved.get('vd13_mount_profile') != mount:
        raise ValueError('Saved mount75 mass/geometry differs from the simulation model')
    return state


def validate_saved_settings(saved, *, mid25=False):
    result = legacy.validate_saved_settings(saved, command_class='VD22ToolCommand')
    scene = saved['scene']['robot']['spawn']
    if Path(scene.get('asset_path', '')).resolve() != URDF.resolve():
        raise ValueError('Saved robot is not the mount75 asset')
    base, tool = (saved['commands'][name] for name in ('base_velocity', 'ee_target'))
    expected_base = dict(class_type=COMMAND_MODULE + 'VD22CurveCommand', forward_speed=FORWARD_SPEED_MPS,
        max_curvature=0., trajectory_curve_offset_scale=0., limit_trajectory_curve_offset_scale=0.,
        rel_standing_envs=0. if mid25 else .20, path_type='turn', curriculum_enabled=False, ground_height=0.,
        resampling_time_range=[31., 31.])
    expected_tool = dict(class_type=COMMAND_MODULE + 'VD22ToolCommand', vd5_ground_transition_steps=0,
        vd5_startup_duration_s=shared.RAMP_S, vd5_seam_trailing_distance=WORK_DISTANCE_M, curriculum_enabled=False)
    if (any(base.get(k) != v for k, v in expected_base.items())
            or base.get('ranges', {}).get('ang_vel_z') != [-shared.COMMAND_CAMERA['yaw_rate_limit'], shared.COMMAND_CAMERA['yaw_rate_limit']]
            or any(tool.get(k) != v for k, v in expected_tool.items())):
        raise ValueError('Saved VD22 gait command settings differ')
    result.update(trajectory_scope=('VD22 mid25' if mid25 else 'VD22 gait/hold')+', straight-only, moving nominal reset',
                  hold_rim_clearance_m=RIM_CLEARANCE_M, work_distance_m=WORK_DISTANCE_M)
    return result


def hold_command(base_position, base_quaternion, start_position_w, start_quaternion_w, time_s, *, lateral_m=0.):
    """VD22ToolCommand hold: yaw-frame offset, final working-axis rim height, startup blend."""
    base = np.asarray(base_position)
    rotation = shared.quaternion_matrix(base_quaternion)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    desired_q_b = shared.quaternion_from_euler_xyz(0., shared.PITCH, math.pi)
    desired_axis_w = rotation @ shared.quaternion_matrix(desired_q_b)[:, 0]
    candidate = np.array((base[0] - WORK_DISTANCE_M * math.cos(yaw) - lateral_m * math.sin(yaw),
                          base[1] - WORK_DISTANCE_M * math.sin(yaw) + lateral_m * math.cos(yaw),
                          shared.tube_tip_height(desired_axis_w[2], RIM_CLEARANCE_M)))
    fraction = shared.startup_fraction(time_s, shared.RAMP_S)
    target_w = start_position_w + fraction * (candidate - start_position_w)
    start_q_b = shared.quaternion_multiply(shared.quaternion_conjugate(base_quaternion), start_quaternion_w)
    target_q_b = shared.normalized_lerp_quaternion(start_q_b, desired_q_b, fraction)
    return np.r_[rotation.T @ (target_w - base), target_q_b], target_w, fraction

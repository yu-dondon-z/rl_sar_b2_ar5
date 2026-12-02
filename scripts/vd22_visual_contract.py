"""VD22 track-rear-fov checkpoint contract for the rendered dual-camera runner."""
from pathlib import Path

import vd22_mujoco_gait as gait
from vd12_geometry_guard import ASSETS, load_pure_module

legacy = gait.legacy
shared = gait.shared
EXPERIMENT = gait.EXPERIMENT
DEFAULT_CHECKPOINT = Path(
    '/home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd22_staged_amp/'
    '2026-11-20_11-02-00_vd22_track_rear_fov_from_mid25_999/model_5000.pt'
)
ROBOT_VERSION = gait.ROBOT_VERSION
WORK_DISTANCE_M = gait.WORK_DISTANCE_M
URDF = gait.URDF
URDF_SHA256 = gait.URDF_SHA256
TCP_POSITION = gait.TCP_POSITION
TCP_ROTATION = gait.TCP_ROTATION
MujocoGunGeometryGuard = gait.MujocoGunGeometryGuard
validate_model = gait.validate_model
evaluation = gait.evaluation
load_yaml = legacy.load_yaml

TRACK_PROFILE = {
    'version': 2,
    'stage': 'track',
    'modes': ['hold', 'move', 'seam'],
    'probabilities': [0.0, 0.0, 1.0],
    'laterality_amplitude_m': [0.02, 0.06],
    'laterality_period_s': [5.0, 8.0],
    'hold_rim_clearance_m': 0.035,
    'forward_speed_mps': 0.2,
    'max_curvature_per_m': 0.5,
    'turn_angle_rad': [0.3490658503988659, 0.7853981633974483],
    'turn_count': 2,
    'straight_lead_in_m': 1.75,
    'turn_gap_m': 1.0,
    'seam_standoff_m': 0.95,
    'standing_env_fraction': 0.0,
    'seam_only': True,
    'rear_geometry': 'measured_d435i_visible_arc_v1',
}


def validate_checkpoint(checkpoint, agent, saved, profile):
    state = legacy.validate_checkpoint(
        checkpoint, agent, saved, profile, expected=EXPERIMENT,
        startup_profile=gait.evaluation.STARTUP_PROFILE,
        work_distance=WORK_DISTANCE_M, ground_transition_steps=0,
    )
    if (checkpoint.get('vd22_stage_profile') != TRACK_PROFILE
            or saved.get('vd22_stage_profile') != TRACK_PROFILE):
        raise ValueError('This visual runner accepts only the VD22 track stage')
    speed_profile = checkpoint.get('vd22_speed_profile', {})
    if speed_profile != saved.get('vd22_speed_profile'):
        raise ValueError('VD22 speed profile differs between checkpoint and saved environment')
    if (speed_profile.get('version') != 1
            or speed_profile.get('forward_weight') != 6.0
            or speed_profile.get('forward_std_mps') != 0.2
            or speed_profile.get('lateral_weight') != -0.75
            or speed_profile.get('lateral_filter') !=
            'signed body-frame velocity tracking error, updated at actor rate, reset per episode'):
        raise ValueError('Unexpected VD22 tracking speed objective')
    if not checkpoint.get('vd22_source_checkpoint'):
        raise ValueError('VD22 stage transfer provenance is missing')
    mount = gait.evaluation.mount.mount_profile()
    if checkpoint.get('vd13_mount_profile') != mount or saved.get('vd13_mount_profile') != mount:
        raise ValueError('VD22 mount75 mass/geometry differs from the MuJoCo model')
    return state


def validate_saved_settings(saved):
    result = legacy.validate_saved_settings(saved, command_class='VD22RearFovCommand')
    commands = saved.get('commands', {})
    base = commands.get('base_velocity', {})
    tool = commands.get('ee_target', {})
    expected_base = {
        'class_type': 'b2_z1.tasks.manager_based.b2_z1.mdp.commands.vd22_staged_command:VD22CurveCommand',
        'forward_speed': 0.2,
        'max_curvature': 0.5,
        'path_type': 'turn',
        'turn_count_range': [2, 2],
        'turn_angle_range': [0.3490658503988659, 0.7853981633974483],
        'turn_start_distance': 1.75,
        'turn_gap_distance': 1.0,
        'trajectory_num_points': 192,
        'camera_update_period': 0.1,
    }
    if any(base.get(key) != value for key, value in expected_base.items()):
        raise ValueError('Saved VD22 front-path command settings differ')
    expected_tool = {
        'class_type': 'b2_z1.tasks.manager_based.b2_z1.mdp.commands.vd22_rear_command:VD22RearFovCommand',
        'vd5_seam_trailing_distance': 0.95,
    }
    if any(tool.get(key) != value for key, value in expected_tool.items()):
        raise ValueError('Saved VD22 rear-FOV command settings differ')
    result.update(
        stage='track-rear-fov',
        actor_interface='70 observations: front velocity command + rear TCP pose + proprioception; 18 joint-position actions',
        command_source='rendered paired front RGB and rear RGB-D through the existing perception/controller chain',
        rear_work_distance_m=0.95,
        trajectory_scope='MuJoCo rendered-road curvature is separately bounded by the CLI; not a training-distribution equivalence claim',
    )
    return result

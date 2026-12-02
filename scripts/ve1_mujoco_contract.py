"""Isolated 19-DOF MuJoCo sensor/actuator adapter, observation builder, and guard for VE1.

Reads *only* joint encoders and ideal IMU sensors from data.sensordata; never exposes
world base pose, world seam coordinates, or privileged critic observations to the actor.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from vd12_geometry_guard import clearance_decision, load_pure_module
from ve1_mujoco_scene import (
    VE1_ACTOR_JOINT_NAMES,
    VE1_ACTUATOR_SPECS,
    VE1_ARM_JOINT_NAMES,
    VE1_ASSETS_DIR,
    VE1_DEFAULT_JOINT_POS,
    VE1_TCP_POS_IN_LINK7,
    VE1_TCP_ROT_IN_LINK7,
    VE1_URDF_PATH,
    VE1_WORK_DISTANCE_M,
    quaternion_from_matrix,
    ve1_urdf_manifest,
)

VE1_EXPERIMENT = 'b2_ar5_ve1_staged_amp'
VE1_DEFAULT_CHECKPOINT = Path('/home/dong/b2_z1_VD2/releases/ve1_track_current/model_4500.pt')
VE1_LOCKED_JOINTS = ('joint3', 'joint5')
VE1_FEET = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')

VE1_DEFAULT_Q19 = np.array([VE1_DEFAULT_JOINT_POS[n] for n in VE1_ACTOR_JOINT_NAMES], dtype=np.float64)
VE1_ACTION_SCALE19 = np.array(
    [0.0 if n in VE1_LOCKED_JOINTS else 0.25 for n in VE1_ACTOR_JOINT_NAMES],
    dtype=np.float64,
)
VE1_ARM_INDICES = [VE1_ACTOR_JOINT_NAMES.index(n) for n in VE1_ARM_JOINT_NAMES]


def _finite(value, shape, desc: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f'{desc} must have finite shape {shape}, got {arr.shape}')
    return arr


def _named_id(model, kind, name: str) -> int:
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise ValueError(f'Missing VE1 MuJoCo component: {name}')
    return int(idx)


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _urdf_origin(elem: ET.Element):
    orig = elem.find('origin')
    xyz = np.fromstring(orig.get('xyz', '0 0 0'), sep=' ') if orig is not None else np.zeros(3)
    rpy = np.fromstring(orig.get('rpy', '0 0 0'), sep=' ') if orig is not None else np.zeros(3)
    r, p, y = rpy
    mat = (
        _axis_rotation((0.0, 0.0, 1.0), y)
        @ _axis_rotation((0.0, 1.0, 0.0), p)
        @ _axis_rotation((1.0, 0.0, 0.0), r)
    )
    return xyz, mat


def ve1_encoder_tcp_pose(q_arm7, urdf_path: Path = VE1_URDF_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 7-DOF forward kinematics from base_link to VE1 tool_tcp on ar5_link7."""
    q = _finite(q_arm7, (7,), 'arm encoder q7')
    robot = ET.parse(str(Path(urdf_path).resolve())).getroot()
    parents = {j.find('child').get('link'): j for j in robot.findall('joint')}
    chain = []
    child = 'ar5_link7'
    while child != 'base_link':
        if child not in parents or len(chain) > len(parents):
            raise ValueError('ar5_link7 has no URDF chain to base_link')
        j = parents[child]
        jname = j.get('name')
        idx = VE1_ARM_JOINT_NAMES.index(jname) if jname in VE1_ARM_JOINT_NAMES else None
        if idx is None and j.get('type') != 'fixed':
            raise ValueError(f'Unexpected moving joint in VE1 arm chain: {jname}')
        axis_el = j.find('axis')
        axis = np.fromstring('1 0 0' if axis_el is None else axis_el.get('xyz', '1 0 0'), sep=' ')
        chain.append((*_urdf_origin(j), axis, idx))
        child = j.find('parent').get('link')
    pos = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    for offset, fixed_r, axis, idx in reversed(chain):
        pos = pos + rot @ offset
        rot = rot @ fixed_r
        if idx is not None:
            rot = rot @ _axis_rotation(axis, float(q[idx]))
    tcp_pos = pos + rot @ np.asarray(VE1_TCP_POS_IN_LINK7, dtype=np.float64)
    tcp_rot = rot @ VE1_TCP_ROT_IN_LINK7
    return tcp_pos, quaternion_from_matrix(tcp_rot)


def build_ve1_actor_observation(
    base_command_b, tool_pose_b, sensor: dict, default_q19, last_action19
) -> np.ndarray:
    """Build VE1's exact 73-dim actor observation matching Isaac Lab's clip-then-scale contract.

    Layout: velocity_commands(3), target_commands(7), base_ang_vel*0.2(3),
    projected_gravity(3), joint_pos_rel(19), joint_vel_rel*0.05(19), last_action(19).
    """
    base = _finite(base_command_b, (3,), 'base_command_b')
    tool = _finite(tool_pose_b, (7,), 'tool_pose_b')
    if abs(float(np.linalg.norm(tool[3:])) - 1.0) > 1e-3:
        raise ValueError('tool_pose_b quaternion must be unit wxyz')
    omega = _finite(sensor['gyro_b'], (3,), 'gyro_b')
    gravity = _finite(sensor['gravity_b'], (3,), 'gravity_b')
    q = _finite(sensor['q'], (19,), 'joint_pos19')
    qd = _finite(sensor['qd'], (19,), 'joint_vel19')
    default = _finite(default_q19, (19,), 'default_q19')
    prev = _finite(last_action19, (19,), 'last_action19')
    terms = (
        np.clip(base, -100.0, 100.0),
        np.clip(tool, -100.0, 100.0),
        np.clip(omega, -100.0, 100.0) * 0.2,
        np.clip(gravity, -100.0, 100.0),
        np.clip(q - default, -100.0, 100.0),
        np.clip(qd, -100.0, 100.0) * 0.05,
        np.clip(prev, -100.0, 100.0),
    )
    obs = np.concatenate(terms).astype(np.float32)
    if obs.shape != (73,) or not np.isfinite(obs).all():
        raise ValueError(f'Invalid VE1 actor observation shape/values: {obs.shape}')
    return obs


def ve1_processed_joint_target(default_q19, action19) -> np.ndarray:
    """Apply VE1 per-joint action scale (0.25 active, 0.0 locked J3/J5) + clip."""
    default = _finite(default_q19, (19,), 'default_q19')
    act = _finite(action19, (19,), 'action19')
    return np.clip(default + VE1_ACTION_SCALE19 * act, -100.0, 100.0)


class VE1MujocoAdapter:
    """Bind VE1 19-DOF actor order by name with exact per-joint PD gains and limits."""

    def __init__(self, model, *, physx_implicit_position: bool = True):
        if (model.nq, model.nv, model.nu) != (26, 25, 19):
            raise ValueError(f'VE1 requires (nq=26, nv=25, nu=19), got {(model.nq, model.nv, model.nu)}')
        self.arm_mask19 = np.array([n in VE1_ARM_JOINT_NAMES for n in VE1_ACTOR_JOINT_NAMES], dtype=bool)
        self.source_kp19 = np.array([VE1_ACTUATOR_SPECS[n][0] for n in VE1_ACTOR_JOINT_NAMES], dtype=np.float64)
        self.source_kd19 = np.array([VE1_ACTUATOR_SPECS[n][1] for n in VE1_ACTOR_JOINT_NAMES], dtype=np.float64)
        self.effort_limit19 = np.array([VE1_ACTUATOR_SPECS[n][2] for n in VE1_ACTOR_JOINT_NAMES], dtype=np.float64)
        self.velocity_limit19 = np.array([VE1_ACTUATOR_SPECS[n][3] for n in VE1_ACTOR_JOINT_NAMES], dtype=np.float64)
        self.default_q19 = VE1_DEFAULT_Q19.copy()

        joint_ids, actuator_ids, q_addrs, qd_addrs = [], [], [], []
        for idx, name in enumerate(VE1_ACTOR_JOINT_NAMES):
            arm = bool(self.arm_mask19[idx])
            kp, kd, effort = self.source_kp19[idx], self.source_kd19[idx], self.effort_limit19[idx]
            joint = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError('VE1 joint must be hinge: ' + name)
            act = _named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name + '_motor')
            if (model.actuator_trntype[act] != mujoco.mjtTrn.mjTRN_JOINT
                    or model.actuator_trnid[act, 0] != joint
                    or not model.actuator_forcelimited[act]
                    or not np.allclose(model.actuator_forcerange[act], [-effort, effort])):
                raise ValueError('VE1 actuator transmission/force mismatch: ' + name)
            expected_bias = [0.0, -kp, -kd] if arm else [0.0, 0.0, 0.0]
            expected_type = mujoco.mjtBias.mjBIAS_AFFINE if arm else mujoco.mjtBias.mjBIAS_NONE
            if (model.actuator_biastype[act] != expected_type
                    or not np.isclose(model.actuator_gainprm[act, 0], kp if arm else 1.0)
                    or not np.allclose(model.actuator_biasprm[act, :3], expected_bias)):
                raise ValueError('VE1 actuator PD contract mismatch: ' + name)
            q_addrs.append(self._sensor(model, name + '_pos', mujoco.mjtSensor.mjSENS_JOINTPOS, 1, mujoco.mjtObj.mjOBJ_JOINT, joint))
            qd_addrs.append(self._sensor(model, name + '_vel', mujoco.mjtSensor.mjSENS_JOINTVEL, 1, mujoco.mjtObj.mjOBJ_JOINT, joint))
            joint_ids.append(joint)
            actuator_ids.append(act)

        self.joint_ids19 = np.array(joint_ids, dtype=int)
        self.actuator_ids19 = np.array(actuator_ids, dtype=int)
        self._q_addresses = np.array(q_addrs, dtype=int)
        self._qd_addresses = np.array(qd_addrs, dtype=int)

        site = _named_id(model, mujoco.mjtObj.mjOBJ_SITE, 'imu')
        base = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        if model.site_bodyid[site] != base or not np.allclose(model.site_quat[site], [1, 0, 0, 0]):
            raise ValueError('VE1 IMU site must align with base_link')
        self._gyro_address = self._sensor(model, 'imu_gyro', mujoco.mjtSensor.mjSENS_GYRO, 3, mujoco.mjtObj.mjOBJ_SITE, site)
        self._orientation_address = self._sensor(model, 'imu_orientation', mujoco.mjtSensor.mjSENS_FRAMEQUAT, 4, mujoco.mjtObj.mjOBJ_SITE, site)

        self.physx_implicit_position = bool(physx_implicit_position)
        self.arm_discrete_kd19 = self.source_kd19.copy()
        if self.physx_implicit_position:
            if model.opt.integrator not in (mujoco.mjtIntegrator.mjINT_IMPLICIT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
                raise ValueError('Implicit position conversion requires implicit integrator')
            h = float(model.opt.timestep)
            for idx in range(19):
                if self.arm_mask19[idx]:
                    discrete_kd = self.source_kd19[idx] + h * self.source_kp19[idx]
                    self.arm_discrete_kd19[idx] = discrete_kd
                    model.actuator_biasprm[self.actuator_ids19[idx], 2] = -discrete_kd

    @staticmethod
    def _sensor(model, name: str, kind, dim: int, obj_type, obj_id: int) -> int:
        sid = _named_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if (model.sensor_type[sid] != kind or model.sensor_dim[sid] != dim
                or model.sensor_objtype[sid] != obj_type or model.sensor_objid[sid] != obj_id):
            raise ValueError('VE1 sensor mismatch: ' + name)
        return int(model.sensor_adr[sid])

    def _read_encoders(self, data):
        q = _finite(data.sensordata[self._q_addresses], (19,), 'joint encoders19').copy()
        qd = _finite(data.sensordata[self._qd_addresses], (19,), 'joint velocities19').copy()
        return q, qd

    def read_proprioception(self, data) -> dict:
        q, qd = self._read_encoders(data)
        gyro = _finite(data.sensordata[self._gyro_address:self._gyro_address + 3], (3,), 'IMU gyro').copy()
        att = _finite(data.sensordata[self._orientation_address:self._orientation_address + 4], (4,), 'IMU quat')
        norm = float(np.linalg.norm(att))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError('IMU attitude must be unit wxyz')
        w, x, y, z = att / norm
        gravity = np.array((2.0 * (w * y - x * z), -2.0 * (y * z + w * x), 2.0 * (x * x + y * y) - 1.0))
        return {'gyro_b': gyro, 'gravity_b': gravity, 'q': q, 'qd': qd}

    def apply_targets(self, data, target19) -> dict:
        target = _finite(target19, (19,), 'joint targets19')
        q, qd = self._read_encoders(data)
        requested = self.source_kp19 * (target - q) - self.arm_discrete_kd19 * qd
        effort = np.clip(requested, -self.effort_limit19, self.effort_limit19)
        controls = np.where(self.arm_mask19, target, effort)
        data.ctrl[self.actuator_ids19] = controls
        return {'effort19': effort, 'actuator_ctrl19': controls}


class VE1GunGeometryGuard:
    """Whole-rod analytical clearance guard pinned to VE1's geometry contract (20 mm soft margin)."""

    def __init__(self, model, *, urdf_path: Path = VE1_URDF_PATH, dtype=torch.float32):
        import sys
        import types

        self.model = model
        self.urdf_path = Path(urdf_path).resolve(strict=True)
        pkg_name = '_ve1_deploy_assets_pkg'
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(VE1_ASSETS_DIR)]
            sys.modules[pkg_name] = pkg
        vd12_c = load_pure_module(f'{pkg_name}.vd12_contract', VE1_ASSETS_DIR / 'vd12_contract.py')
        sys.modules[f'{pkg_name}.vd12_contract'] = vd12_c
        ve1_c = load_pure_module(f'{pkg_name}.ve1_contract', VE1_ASSETS_DIR / 've1_contract.py')
        geometry = load_pure_module('vd12_geometry_ve1_deploy', VE1_ASSETS_DIR / 'vd12_geometry.py')

        self.profile = ve1_c.geometry_profile(self.urdf_path)
        runtime = [(i, model.body(i).name) for i in range(1, model.nbody)]
        available = {name: i for i, name in runtime}
        self.body_names = tuple(name for _, name in runtime)
        self.body_indices = np.asarray([available[n] for n in self.body_names], dtype=int)
        self.dtype = dtype
        self.geometry = geometry.GunRobotClearance(
            self.urdf_path,
            self.body_names,
            device='cpu',
            dtype=dtype,
            numerical_guard_m=self.profile['numerical_guard_m'],
            minimum_quaternion_norm=self.profile['minimum_quaternion_norm'],
        )
        self.metadata = dict(
            adapter_version=1,
            profile=dict(self.profile),
            geometry_registry=self.geometry.metadata,
            actual_body_names=list(self.body_names),
        )

    def evaluate(self, data) -> dict:
        pos = np.asarray(data.xpos)[self.body_indices].copy()
        quat = np.asarray(data.xquat)[self.body_indices].copy()
        with torch.inference_mode():
            res = self.geometry(
                torch.tensor(pos[None], dtype=self.dtype),
                torch.tensor(quat[None], dtype=self.dtype),
            )
        minimum = float(res['minimum_clearance_lower_bound_m'][0].item())
        pair = int(res['minimum_pair_index'][0].item())
        dec = clearance_decision(minimum, bool(res['input_valid'][0].item()), self.profile)
        dec.update(
            minimum_clearance_lower_bound_m=minimum,
            minimum_pair_index=pair,
            minimum_pair_name=self.geometry.pair_names[pair] if pair >= 0 else None,
        )
        return dec


def validate_ve1_checkpoint(checkpoint: dict, agent: dict, saved: dict) -> dict:
    """Verify VE1 Stage 3 (track / track_rear_fov) checkpoint compatibility."""
    if checkpoint.get('training_experiment_name') != VE1_EXPERIMENT or agent.get('experiment_name') != VE1_EXPERIMENT:
        raise ValueError(f'Requires a {VE1_EXPERIMENT} checkpoint and agent config')
    stage_prof = checkpoint.get('ve1_stage_profile', {})
    if stage_prof.get('stage') != 'track':
        raise ValueError(f'VE1 visual deployment requires a track-stage checkpoint, got {stage_prof.get("stage")!r}')
    if stage_prof.get('seam_standoff_m') != VE1_WORK_DISTANCE_M:
        raise ValueError('VE1 checkpoint seam_standoff_m differs from 0.95 m')
    if agent.get('empirical_normalization') is not False or 'obs_norm_state_dict' in checkpoint:
        raise ValueError('VE1 deployment expects unnormalized observations')
    policy = agent.get('policy', {})
    if policy.get('activation') != 'elu' or policy.get('actor_hidden_dims') != [512, 256, 128]:
        raise ValueError('Unexpected VE1 actor MLP architecture')
    action_cfg = saved.get('actions', {}).get('JointPositionAction', {})
    scale = action_cfg.get('scale', {})
    if not isinstance(scale, dict) or scale.get('joint[35]') != 0.0:
        raise ValueError('VE1 saved env must lock joint3 and joint5 with scale 0.0')
    manifest = ve1_urdf_manifest()
    geom = checkpoint.get('vd12_geometry_profile', {})
    if geom.get('urdf_sha256') != manifest['urdf_sha256']:
        raise ValueError('VE1 checkpoint URDF SHA256 differs from current b2_ar5_ve1.urdf')
    return dict(
        stage_key=stage_prof.get('stage_key'),
        trained_max_curvature_per_m=stage_prof.get('max_curvature_per_m'),
        seam_standoff_m=stage_prof.get('seam_standoff_m'),
        iteration=int(checkpoint.get('iter', -1)),
    )


def load_ve1_actor(checkpoint: dict) -> torch.nn.Sequential:
    actor = torch.nn.Sequential(
        torch.nn.Linear(73, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 19),
    ).eval()
    weights = {k[6:]: v for k, v in checkpoint['model_state_dict'].items() if k.startswith('actor.')}
    actor.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError('Nonfinite VE1 actor weights')
    return actor

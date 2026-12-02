"""Isolated 19-DOF MuJoCo 74-D PI closed-loop contract, Frame-H observer, and TorchScript exporter for VF2.

Reuses VE1's verified 19-DOF B2 + ROKAE AR5 MuJoCo adapter, 7-DOF encoder FK, and whole-rod
analytical clearance guard while replacing the 7-D open-loop TCP pose command with VF2's
exact 8-D closed-loop PI point-to-line observation in gravity-aligned horizontal frame H:
  - e_perp_h_clamped * 5.0 (3D): strictly orthogonal horizontal point-to-line error + decoupled vertical error
  - t_xy_h (2D): unit forward horizontal tangent of the local observed rear seam line
  - I_t * 10.0 (3D): bounded leaky integral I_t = clip(0.98 * I_{t-1} + dt * e_perp_h_clamped, +/-0.08 m*s)

Computes frame H strictly from onboard IMU projected gravity (zero world yaw/pose or truth fallback).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ve1_mujoco_contract import (
    VE1_ARM_INDICES,
    VE1_DEFAULT_Q19,
    VE1_FEET,
    VE1_LOCKED_JOINTS,
    VE1GunGeometryGuard,
    VE1MujocoAdapter,
    ve1_encoder_tcp_pose,
    ve1_processed_joint_target,
)
from ve1_mujoco_scene import (
    VE1_ACTOR_JOINT_NAMES,
    VE1_URDF_PATH,
    VE1_WORK_DISTANCE_M,
    ve1_urdf_manifest,
)

VF2_EXPERIMENT = 'b2_ar5_vf1_closed_loop_amp'
VF3_EXPERIMENT = 'b2_ar5_vf3_split_closed_loop_amp'
VF2_SUPPORTED_EXPERIMENTS = (VF2_EXPERIMENT, VF3_EXPERIMENT)
VF3_LEG_OBS_INDICES = (0, 1, 2) + tuple(range(11, 74))
VF3_LEG_ACTION_INDICES = (0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13)
VF3_ARM_ACTION_INDICES = (4, 9, 14, 15, 16, 17, 18)
# MuJoCo + leg/IMU motion-compensated vision champion (30s full lifecycle: 4.1mm p50, 4.1mm under +40mm bias).
VF2_DEFAULT_CHECKPOINT = Path('/home/dong/b2_z1_VD2/releases/vf2_rear_fov_current/stage3_model_5000.pt')
# Stage 4 uncompensated 40-100ms delayed rear-FOV specialist checkpoint.
VF2_STAGE4_REAR_FOV_CHECKPOINT = Path('/home/dong/b2_z1_VD2/releases/vf2_rear_fov_current/model_2500.pt')
VF2_STAGE3_REFERENCE_CHECKPOINT = VF2_DEFAULT_CHECKPOINT

VF2_OBS_DIM = 74
VF2_LINE_OBS_DIM = 8
VF2_ERR_SCALE = 5.0
VF2_LAT_CLAMP_M = 0.15
VF2_Z_CLAMP_M = 0.25
VF2_INTEGRAL_DECAY = 0.98
VF2_INTEGRAL_CLAMP_MS = 0.08
VF2_INTEGRAL_OBS_SCALE = 10.0


def _finite(value, shape, desc: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f'{desc} must have finite shape {shape}, got {arr.shape}')
    return arr


def _unit_2d(vec_xy: np.ndarray, fallback: tuple[float, float] = (1.0, 0.0)) -> np.ndarray:
    v = np.asarray(vec_xy, dtype=np.float64).reshape(2)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n <= 1.0e-8:
        return np.asarray(fallback, dtype=np.float64)
    return v / n


def gravity_to_horizontal_rotation(gravity_b) -> np.ndarray:
    """Compute pure pitch/roll de-tilting matrix R_HB from onboard IMU projected gravity.

    Matches Isaac Lab's ``yaw_only_quat_wxyz(base_quat_w)`` exactly:
    if ``R_WB = R_z(yaw) @ R_y(pitch) @ R_x(roll)`` and ``gravity_b = R_WB^T @ [0, 0, -1]``,
    then ``R_HB = R_z(yaw)^T @ R_WB = R_y(pitch) @ R_x(roll)`` maps any vector in ``base_link`` B
    into the gravity-aligned yaw-only horizontal frame H without requiring world yaw or pose.
    """
    g = _finite(gravity_b, (3,), 'gravity_b')
    norm = float(np.linalg.norm(g))
    if norm <= 1.0e-8:
        raise ValueError('gravity_b norm must be positive')
    g = g / norm
    # Row 3 of R_y(p) @ R_x(r) is [-sin(p), cos(p)*sin(r), cos(p)*cos(r)] = -gravity_b.
    pitch = math.asin(float(np.clip(g[0], -1.0, 1.0)))
    roll = math.atan2(float(-g[1]), float(-g[2]))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array(((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp)), dtype=np.float64)
    rx = np.array(((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr)), dtype=np.float64)
    return ry @ rx


def fit_local_tangent_xy_h(
    points_h: np.ndarray,
    query_xy_h: np.ndarray,
    *,
    window_m: float = 0.65,
    min_points: int = 3,
    min_span_m: float = 0.08,
) -> tuple[np.ndarray, bool]:
    """Fit unit forward horizontal seam tangent in frame H via local 2D PCA.

    Exact NumPy counterpart of ``vf1_line_geometry.fit_local_line_from_visible_points``
    for pure-vision deployment on motion-compensated rear RGB-D seam points.
    """
    pts = np.asarray(points_h, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < min_points or not np.isfinite(pts).all():
        return np.array((1.0, 0.0), dtype=np.float64), False
    pts_xy = pts[:, :2]
    q_xy = _finite(query_xy_h, (2,), 'query_xy_h')

    dist = np.linalg.norm(pts_xy - q_xy[None, :], axis=1)
    local_mask = dist <= float(window_m)
    if int(np.count_nonzero(local_mask)) >= min_points:
        use_mask = local_mask
    else:
        min_d = float(dist.min())
        use_mask = (dist <= (min_d + 0.45)) & (min_d <= 1.10)

    count = int(np.count_nonzero(use_mask))
    if count < min_points:
        return np.array((1.0, 0.0), dtype=np.float64), False

    sel = pts_xy[use_mask]
    mean_xy = sel.mean(axis=0)
    centered = sel - mean_xy[None, :]
    cxx = float(np.sum(centered[:, 0] * centered[:, 0]))
    cyy = float(np.sum(centered[:, 1] * centered[:, 1]))
    cxy = float(np.sum(centered[:, 0] * centered[:, 1]))
    trace = cxx + cyy
    diff = cxx - cyy
    disc = math.sqrt(max(0.0, diff * diff + 4.0 * cxy * cxy))
    lam1 = 0.5 * (trace + disc)
    if lam1 <= 1.0e-6:
        return np.array((1.0, 0.0), dtype=np.float64), False

    if diff >= 0.0:
        vx, vy = lam1 - cyy, cxy
    else:
        vx, vy = cxy, lam1 - cxx
    if abs(vx) + abs(vy) < 1.0e-12:
        vx, vy = 1.0, 0.0
    tangent = _unit_2d(np.array((vx, vy), dtype=np.float64))

    # Orient consistently with rear-to-front (+X) travel order of observed rear points.
    idx = np.nonzero(use_mask)[0].astype(np.float64)
    idx_centered = idx - float(idx.mean())
    order_dir = np.sum(idx_centered[:, None] * centered, axis=0)
    if float(np.dot(order_dir, tangent)) < 0.0:
        tangent = -tangent
    # Ensure forward orientation along robot +X when path points are reversed.
    if float(tangent[0]) < 0.0:
        tangent = -tangent

    proj_s = centered @ tangent
    span = float(proj_s.max() - proj_s.min())
    if span < float(min_span_m):
        return np.array((1.0, 0.0), dtype=np.float64), False
    return tangent, True


class VF2ClosedLoopObserver:
    """Stateful 50 Hz PI point-to-line observer in gravity-aligned horizontal frame H.

    Strictly uses onboard IMU gravity, 7-DOF encoder FK, and motion-compensated rear vision
    (anchor working point + optional observed rear centerline points for local tangent).
    """

    def __init__(
        self,
        *,
        err_scale: float = VF2_ERR_SCALE,
        lat_clamp_m: float = VF2_LAT_CLAMP_M,
        z_clamp_m: float = VF2_Z_CLAMP_M,
        integral_decay: float = VF2_INTEGRAL_DECAY,
        integral_clamp_ms: float = VF2_INTEGRAL_CLAMP_MS,
        integral_obs_scale: float = VF2_INTEGRAL_OBS_SCALE,
    ):
        self.err_scale = float(err_scale)
        self.lat_clamp_m = float(lat_clamp_m)
        self.z_clamp_m = float(z_clamp_m)
        self.integral_decay = float(integral_decay)
        self.integral_clamp_ms = float(integral_clamp_ms)
        self.integral_obs_scale = float(integral_obs_scale)
        self.integral_ms = np.zeros(3, dtype=np.float64)
        self.last_t_xy_h = np.array((1.0, 0.0), dtype=np.float64)

    def reset(self) -> None:
        self.integral_ms[:] = 0.0
        self.last_t_xy_h = np.array((1.0, 0.0), dtype=np.float64)

    def update(
        self,
        target_b,
        tcp_b,
        gravity_b,
        dt_s: float = 0.02,
        *,
        rear_points_b=None,
        freeze_integral: bool = False,
        eval_bias_b=None,
    ) -> tuple[np.ndarray, dict]:
        """Compute 8-D PI closed-loop line observation ``[5*e_perp_h, t_xy_h, 10*I_t]``."""
        tgt_b = _finite(target_b, (3,), 'target_b')
        tip_b = _finite(tcp_b, (3,), 'tcp_b')
        if eval_bias_b is not None:
            tip_b = tip_b + _finite(eval_bias_b, (3,), 'eval_bias_b')
        r_hb = gravity_to_horizontal_rotation(gravity_b)

        tgt_h = r_hb @ tgt_b
        tip_h = r_hb @ tip_b

        tangent_valid = False
        if rear_points_b is not None and len(rear_points_b) >= 3:
            pts_b = np.asarray(rear_points_b, dtype=np.float64)
            if pts_b.ndim == 2 and pts_b.shape[1] == 3 and np.isfinite(pts_b).all():
                pts_h = pts_b @ r_hb.T
                t_fit, tangent_valid = fit_local_tangent_xy_h(pts_h, tip_h[:2])
                if tangent_valid:
                    self.last_t_xy_h = t_fit
        t_xy_h = self.last_t_xy_h.copy()
        left_xy_h = np.array((-t_xy_h[1], t_xy_h[0]), dtype=np.float64)

        delta_h = tgt_h - tip_h
        signed_lat_err = float(np.dot(delta_h[:2], left_xy_h))
        e_xy_h_unclamped = signed_lat_err * left_xy_h
        ez_h_unclamped = float(delta_h[2])
        e_perp_h_unclamped = np.array(
            (e_xy_h_unclamped[0], e_xy_h_unclamped[1], ez_h_unclamped), dtype=np.float64
        )

        # Radial horizontal clamp preserves orthogonal direction; independent Z clamp.
        lat_norm = float(np.linalg.norm(e_xy_h_unclamped))
        if lat_norm > self.lat_clamp_m:
            e_xy_h_clamped = e_xy_h_unclamped * (self.lat_clamp_m / lat_norm)
        else:
            e_xy_h_clamped = e_xy_h_unclamped
        ez_h_clamped = float(np.clip(ez_h_unclamped, -self.z_clamp_m, self.z_clamp_m))
        e_perp_h_clamped = np.array(
            (e_xy_h_clamped[0], e_xy_h_clamped[1], ez_h_clamped), dtype=np.float64
        )

        if not freeze_integral:
            self.integral_ms = np.clip(
                self.integral_decay * self.integral_ms + float(dt_s) * e_perp_h_clamped,
                -self.integral_clamp_ms,
                self.integral_clamp_ms,
            )

        obs_8d = np.concatenate(
            (
                e_perp_h_clamped * self.err_scale,
                t_xy_h,
                self.integral_ms * self.integral_obs_scale,
            )
        ).astype(np.float32)
        if obs_8d.shape != (VF2_LINE_OBS_DIM,) or not np.isfinite(obs_8d).all():
            raise ValueError(f'Invalid VF2 8D line observation: {obs_8d}')

        diag = dict(
            signed_lat_err_m=signed_lat_err,
            ez_h_m=ez_h_unclamped,
            e_perp_h_unclamped=e_perp_h_unclamped.tolist(),
            e_perp_h_clamped=e_perp_h_clamped.tolist(),
            t_xy_h=t_xy_h.tolist(),
            tangent_valid=bool(tangent_valid),
            integral_ms=self.integral_ms.tolist(),
            integral_norm_ms=float(np.linalg.norm(self.integral_ms)),
            obs_8d=obs_8d.tolist(),
        )
        return obs_8d, diag


def build_vf2_actor_observation(
    base_command_b, line_obs_8d, sensor: dict, default_q19, last_action19
) -> np.ndarray:
    """Build VF2's exact 74-dim actor observation matching Isaac Lab's clip-then-scale contract.

    Layout: velocity_commands(3), ee_line_error(8), base_ang_vel*0.2(3),
    projected_gravity(3), joint_pos_rel(19), joint_vel_rel*0.05(19), last_action(19).
    """
    base = _finite(base_command_b, (3,), 'base_command_b')
    line = _finite(line_obs_8d, (VF2_LINE_OBS_DIM,), 'line_obs_8d')
    omega = _finite(sensor['gyro_b'], (3,), 'gyro_b')
    gravity = _finite(sensor['gravity_b'], (3,), 'gravity_b')
    q = _finite(sensor['q'], (19,), 'joint_pos19')
    qd = _finite(sensor['qd'], (19,), 'joint_vel19')
    default = _finite(default_q19, (19,), 'default_q19')
    prev = _finite(last_action19, (19,), 'last_action19')
    terms = (
        np.clip(base, -100.0, 100.0),
        np.clip(line, -100.0, 100.0),
        np.clip(omega, -100.0, 100.0) * 0.2,
        np.clip(gravity, -100.0, 100.0),
        np.clip(q - default, -100.0, 100.0),
        np.clip(qd, -100.0, 100.0) * 0.05,
        np.clip(prev, -100.0, 100.0),
    )
    obs = np.concatenate(terms).astype(np.float32)
    if obs.shape != (VF2_OBS_DIM,) or not np.isfinite(obs).all():
        raise ValueError(f'Invalid VF2 actor observation shape/values: {obs.shape}')
    return obs


class VF3SplitLegArmActor(torch.nn.Module):
    """Pure-PyTorch 74 -> 19 decoupled leg(66->12)/arm(74->7) actor matching VF3 training."""

    def __init__(self, leg_obs_idx: torch.Tensor, scatter_order: torch.Tensor):
        super().__init__()
        self.register_buffer('leg_obs_idx', leg_obs_idx.clone().to(dtype=torch.long))
        self.register_buffer('scatter_order', scatter_order.clone().to(dtype=torch.long))
        self.leg_mlp = torch.nn.Sequential(
            torch.nn.Linear(len(VF3_LEG_OBS_INDICES), 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, len(VF3_LEG_ACTION_INDICES)),
        )
        self.arm_mlp = torch.nn.Sequential(
            torch.nn.Linear(VF2_OBS_DIM, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, len(VF3_ARM_ACTION_INDICES)),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        leg_obs = torch.index_select(observations, dim=-1, index=self.leg_obs_idx)
        leg_actions = self.leg_mlp(leg_obs)
        arm_actions = self.arm_mlp(observations)
        combined = torch.cat((leg_actions, arm_actions), dim=-1)
        return torch.index_select(combined, dim=-1, index=self.scatter_order)


def validate_vf2_checkpoint(checkpoint: dict, agent: dict, saved: dict) -> dict:
    """Verify VF2 (unified 74->19) or VF3 (split leg66/arm74->19) Stage 3/4 checkpoint compatibility."""
    exp = checkpoint.get('training_experiment_name')
    if exp not in VF2_SUPPORTED_EXPERIMENTS or agent.get('experiment_name') != exp:
        raise ValueError(
            f'Requires a {VF2_SUPPORTED_EXPERIMENTS} checkpoint and matching agent config, '
            f'got ckpt={exp!r}, agent={agent.get("experiment_name")!r}'
        )
    is_vf3 = exp == VF3_EXPERIMENT
    stage_prof = checkpoint.get('vf3_stage_profile', {}) if is_vf3 else checkpoint.get('vf1_stage_profile', {})
    tag = 'VF3' if is_vf3 else 'VF2'
    if stage_prof.get('stage') != 'track':
        raise ValueError(f'{tag} deployment requires a track/track_rear_fov checkpoint, got {stage_prof.get("stage")!r}')
    if stage_prof.get('seam_standoff_m') != VE1_WORK_DISTANCE_M:
        raise ValueError(f'{tag} checkpoint seam_standoff_m differs from 0.95 m')
    obs_cfg = stage_prof.get('closed_loop_obs', {})
    if (
        obs_cfg.get('policy_dim') != VF2_OBS_DIM
        or obs_cfg.get('line_error_dim') != VF2_LINE_OBS_DIM
        or obs_cfg.get('frame') != 'gravity_aligned_yaw_only_H'
    ):
        raise ValueError(f'{tag} closed_loop_obs contract mismatch: {obs_cfg}')
    if agent.get('empirical_normalization') is not False or 'obs_norm_state_dict' in checkpoint:
        raise ValueError(f'{tag} deployment expects unnormalized observations')
    policy = agent.get('policy', {})
    if policy.get('activation') != 'elu' or policy.get('actor_hidden_dims') != [512, 256, 128]:
        raise ValueError(f'Unexpected {tag} actor MLP architecture')
    if is_vf3:
        if policy.get('class_name') != 'AMP_SplitLegArmActorCritic':
            raise ValueError(f'VF3 requires AMP_SplitLegArmActorCritic, got {policy.get("class_name")!r}')
        arch = stage_prof.get('actor_architecture', {})
        if (
            arch.get('leg_obs_dim') != len(VF3_LEG_OBS_INDICES)
            or arch.get('arm_obs_dim') != VF2_OBS_DIM
            or arch.get('excluded_leg_obs_slice') != [3, 11]
            or tuple(arch.get('leg_action_indices', ())) != VF3_LEG_ACTION_INDICES
            or tuple(arch.get('arm_action_indices', ())) != VF3_ARM_ACTION_INDICES
        ):
            raise ValueError(f'VF3 actor_architecture contract mismatch: {arch}')
    action_cfg = saved.get('actions', {}).get('JointPositionAction', {})
    scale = action_cfg.get('scale', {})
    if not isinstance(scale, dict) or scale.get('joint[35]') != 0.0:
        raise ValueError(f'{tag} saved env must lock joint3 and joint5 with scale 0.0')
    manifest = ve1_urdf_manifest()
    geom = checkpoint.get('vd12_geometry_profile', {})
    if geom.get('urdf_sha256') != manifest['urdf_sha256']:
        raise ValueError(f'{tag} checkpoint URDF SHA256 differs from current b2_ar5_ve1.urdf')
    return dict(
        experiment=exp,
        series=tag,
        stage_key=stage_prof.get('stage_key'),
        trained_max_curvature_per_m=stage_prof.get('max_curvature_per_m'),
        seam_standoff_m=stage_prof.get('seam_standoff_m'),
        closed_loop_obs=dict(obs_cfg),
        actor_architecture=dict(stage_prof.get('actor_architecture', {})) if is_vf3 else None,
        iteration=int(checkpoint.get('iter', -1)),
    )


def load_vf2_actor(checkpoint: dict) -> torch.nn.Module:
    """Load VF2 (unified 74->19) or VF3 (split leg66/arm74->19) actor from an RSL-RL checkpoint."""
    sd = checkpoint['model_state_dict']
    weights = {k[6:]: v for k, v in sd.items() if k.startswith('actor.')}
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError('Nonfinite VF2/VF3 actor weights')

    is_split = 'leg_mlp.0.weight' in weights or checkpoint.get('training_experiment_name') == VF3_EXPERIMENT
    if is_split:
        leg_obs_idx = weights.get('leg_obs_idx')
        scatter_order = weights.get('scatter_order')
        if leg_obs_idx is None or scatter_order is None:
            raise ValueError('VF3 split actor checkpoint missing leg_obs_idx or scatter_order buffers')
        if tuple(int(i) for i in leg_obs_idx.tolist()) != VF3_LEG_OBS_INDICES:
            raise ValueError(f'VF3 leg_obs_idx mismatch: {leg_obs_idx.tolist()}')
        actor = VF3SplitLegArmActor(leg_obs_idx, scatter_order).eval()
        actor.load_state_dict(weights, strict=True)
        # Runtime sanity check: leg outputs must be strictly invariant to ee_line_error [3:11].
        probe_a = torch.zeros(1, VF2_OBS_DIM, dtype=torch.float32)
        probe_b = probe_a.clone()
        probe_b[0, 3:11] = 2.5
        with torch.inference_mode():
            out_a = actor(probe_a)
            out_b = actor(probe_b)
        if not torch.equal(out_a[0, list(VF3_LEG_ACTION_INDICES)], out_b[0, list(VF3_LEG_ACTION_INDICES)]):
            raise ValueError('VF3 split actor failed runtime zero-leg-leakage check')
        return actor

    actor = torch.nn.Sequential(
        torch.nn.Linear(VF2_OBS_DIM, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 19),
    ).eval()
    actor.load_state_dict(weights, strict=True)
    return actor


def export_vf2_torchscript(checkpoint_path: str | Path, out_path: str | Path) -> Path:
    """Export VF2 74 -> 19 actor MLP to standalone TorchScript and verify exact numeric match."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve(strict=True)
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    actor = load_vf2_actor(checkpoint)
    example = torch.zeros(1, VF2_OBS_DIM, dtype=torch.float32)
    with torch.inference_mode():
        traced = torch.jit.trace(actor, example)
    out = Path(out_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(out))

    # Reload and verify exact equivalence on random inputs.
    reloaded = torch.jit.load(str(out), map_location='cpu').eval()
    torch.manual_seed(7)
    probe = torch.randn(8, VF2_OBS_DIM, dtype=torch.float32)
    with torch.inference_mode():
        y_eager = actor(probe)
        y_jit = reloaded(probe)
    if not torch.allclose(y_eager, y_jit, atol=1.0e-6):
        raise RuntimeError('Exported VF2 TorchScript output deviates from PyTorch eager actor')
    return out


__all__ = [
    'VE1GunGeometryGuard',
    'VE1MujocoAdapter',
    'VE1_ACTOR_JOINT_NAMES',
    'VE1_ARM_INDICES',
    'VE1_DEFAULT_Q19',
    'VE1_FEET',
    'VE1_LOCKED_JOINTS',
    'VE1_URDF_PATH',
    'VE1_WORK_DISTANCE_M',
    'VF2ClosedLoopObserver',
    'VF2_DEFAULT_CHECKPOINT',
    'VF2_ERR_SCALE',
    'VF2_EXPERIMENT',
    'VF2_INTEGRAL_CLAMP_MS',
    'VF2_INTEGRAL_DECAY',
    'VF2_INTEGRAL_OBS_SCALE',
    'VF2_LAT_CLAMP_M',
    'VF2_LINE_OBS_DIM',
    'VF2_OBS_DIM',
    'VF2_STAGE3_REFERENCE_CHECKPOINT',
    'VF2_STAGE4_REAR_FOV_CHECKPOINT',
    'VF2_SUPPORTED_EXPERIMENTS',
    'VF2_Z_CLAMP_M',
    'VF3SplitLegArmActor',
    'VF3_ARM_ACTION_INDICES',
    'VF3_EXPERIMENT',
    'VF3_LEG_ACTION_INDICES',
    'VF3_LEG_OBS_INDICES',
    'build_vf2_actor_observation',
    'export_vf2_torchscript',
    'fit_local_tangent_xy_h',
    'gravity_to_horizontal_rotation',
    'load_vf2_actor',
    'validate_vf2_checkpoint',
    've1_encoder_tcp_pose',
    've1_processed_joint_target',
]

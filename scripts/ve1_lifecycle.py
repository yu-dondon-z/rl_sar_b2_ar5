"""Full operational lifecycle for VE1 (B2 + ROKAE AR5 19-DOF) in MuJoCo.

Phases (zero privileged world pose in any control/alignment/braking computation):
  prone -> pre_stand -> standing_up -> stand_settle -> standing
        -> arm_prepare (unfold stowed -> staging)
        -> rear_work_align (pure-vision 5-DOF IK onto observed rear seam)
        -> ready -> tracking (pure-vision RHANet 73->19 RL actor)
        -> braking (decelerate + 5-DOF vertical rod lift)
        -> return_stand (torque-continuous handoff to standing PD)
        -> arm_lower (retract -> staging -> stowed)
        -> lowering (fold legs to prone) -> idle.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vd5_mujoco_control import quaternion_matrix
from vd14_motion_compensation import FootLoadSensors
from ve1_mujoco_contract import (
    VE1_ARM_INDICES,
    VE1_DEFAULT_Q19,
    VE1_LOCKED_JOINTS,
    VE1MujocoAdapter,
)
from ve1_mujoco_scene import VE1_ACTOR_JOINT_NAMES, VE1_ARM_JOINT_NAMES

VE1_ARM_IDX = np.array(VE1_ARM_INDICES, dtype=int)
VE1_LEG_IDX = np.array([i for i in range(19) if i not in VE1_ARM_INDICES], dtype=int)
VE1_ACTIVE_ARM_LOCAL = np.array(
    [i for i, n in enumerate(VE1_ARM_JOINT_NAMES) if n not in VE1_LOCKED_JOINTS],
    dtype=int,
)
VE1_LOCKED_ARM_LOCAL = np.array(
    [i for i, n in enumerate(VE1_ARM_JOINT_NAMES) if n in VE1_LOCKED_JOINTS],
    dtype=int,
)

# Verified collision-free compact stowed arm posture (rod horizontal over B2 back,
# whole-body COM x = +0.5 mm at prone / +1.5 mm standing, rod-body >= 27 mm, arm-chassis >= 54 mm).
VE1_ARM_STOWED_Q7 = np.array([0.0, -1.35, 0.0, 2.30, 0.0, 0.65, 0.0], dtype=np.float64)
# Trained VE1 high-clearance staging posture (TCP at ~[-0.945, 0, 0.50 m], unobstructed rear camera).
VE1_ARM_STAGE_Q7 = VE1_DEFAULT_Q19[VE1_ARM_IDX].copy()

VE1_PRONE_Z_M = 0.076


def _leg_pose(hip_l: float, hip_r: float, thigh_f: float, thigh_r: float, calf: float, arm_q7: np.ndarray) -> np.ndarray:
    q = VE1_DEFAULT_Q19.copy()
    mapping = {
        'FL_hip_joint': hip_l, 'FR_hip_joint': hip_r, 'RL_hip_joint': hip_l, 'RR_hip_joint': hip_r,
        'FL_thigh_joint': thigh_f, 'FR_thigh_joint': thigh_f, 'RL_thigh_joint': thigh_r, 'RR_thigh_joint': thigh_r,
        'FL_calf_joint': calf, 'FR_calf_joint': calf, 'RL_calf_joint': calf, 'RR_calf_joint': calf,
    }
    for name, val in mapping.items():
        q[VE1_ACTOR_JOINT_NAMES.index(name)] = val
    q[VE1_ARM_IDX] = arm_q7
    return q


def _prone_pose() -> np.ndarray:
    q = VE1_DEFAULT_Q19.copy()
    mapping = {
        'FL_hip_joint': 0.294, 'FR_hip_joint': -0.285, 'RL_hip_joint': 0.286, 'RR_hip_joint': -0.289,
        'FL_thigh_joint': 1.214, 'FR_thigh_joint': 1.212, 'RL_thigh_joint': 1.211, 'RR_thigh_joint': 1.212,
        'FL_calf_joint': -2.803, 'FR_calf_joint': -2.804, 'RL_calf_joint': -2.790, 'RR_calf_joint': -2.800,
    }
    for name, val in mapping.items():
        q[VE1_ACTOR_JOINT_NAMES.index(name)] = val
    q[VE1_ARM_IDX] = VE1_ARM_STOWED_Q7
    return q


VE1_PRONE_Q19 = _prone_pose()
VE1_PRE_STAND_Q19 = _leg_pose(0.10, -0.10, 1.36, 1.36, -2.65, VE1_ARM_STOWED_Q7)
# Level standing stance matched to VE1 RL working height (~535 mm, pitch -0.5 deg):
# keeps entry smooth (~20 mm bz_p2p) AND gives ~30 mm spare rear-camera visibility margin under the rod tip.
VE1_STAND_STOWED_Q19 = _leg_pose(0.10, -0.10, 0.76, 0.78, -1.40, VE1_ARM_STOWED_Q7)
VE1_STAND_STAGE_Q19 = _leg_pose(0.10, -0.10, 0.76, 0.78, -1.40, VE1_ARM_STAGE_Q7)


def _leg_gains(hip_thigh_kp: float, calf_kp: float, kd: float) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros(19, dtype=np.float64)
    kd_arr = np.zeros(19, dtype=np.float64)
    for idx, name in enumerate(VE1_ACTOR_JOINT_NAMES):
        if idx in VE1_LEG_IDX:
            kp[idx] = calf_kp if 'calf' in name else hip_thigh_kp
            kd_arr[idx] = kd
    return kp, kd_arr


FIXED_KP, FIXED_KD = _leg_gains(200.0, 300.0, 3.0)
LOWER_KP, LOWER_KD = _leg_gains(300.0, 450.0, 14.0)
STAND_KP, STAND_KD = _leg_gains(450.0, 675.0, 15.0)
STOP_STAND_KP, STOP_STAND_KD = _leg_gains(450.0, 675.0, 24.0)
POLICY_KP, POLICY_KD = _leg_gains(160.0, 160.0, 5.0)


def smooth_blend(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    t = float(np.clip(fraction, 0.0, 1.0))
    u = t * t * (3.0 - 2.0 * t)
    return start + (end - start) * u


class LifecycleInterrupted(Exception):
    """Raised cleanly when user stops or closes viewer during a lifecycle transition."""


def check_ve1_tube_clearance(phase: str, body_m: float, floor_m: float) -> None:
    if not np.isfinite(body_m) or not np.isfinite(floor_m):
        raise RuntimeError(f'{phase}: nonfinite rod clearance: body={body_m}, floor={floor_m}')
    floor_violation = (floor_m <= 0.0) if phase in ('tracking', 'braking_init') else (floor_m < 0.002)
    if floor_violation or body_m < 0.005:
        rule = '> 0' if phase in ('tracking', 'braking_init') else '>= 0.002'
        raise RuntimeError(
            f'{phase}: VE1 rod clearance guard tripped: floor={floor_m:.5f} m (req {rule}), '
            f'body={body_m:.5f} m (req >= 0.005)'
        )


class VE1Lifecycle:
    """Manages prone -> stand -> unfold -> visual align -> track -> brake/lift -> stow -> prone."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        adapter: VE1MujocoAdapter,
        constraint,
        output_dir: Path,
        *,
        display_fn=None,
    ):
        self.m = model
        self.d = data
        self.adapter = adapter
        self.constraint = constraint
        self.output = Path(output_dir)
        self.display = display_fn or (lambda: None)

        self.rod_geom = model.geom('vd10_hollow_gun_collision').id
        self.link7_body = model.body('ar5_link7').id
        self.floor_geom = model.geom('tape_ground_contact').id
        self.other_geoms = [
            i for i in range(model.ngeom)
            if i != self.rod_geom and model.geom_bodyid[i] != 0
            and model.geom_bodyid[i] != self.link7_body
            and model.geom_contype[i] != 0
        ]

        self.loads = FootLoadSensors(model)
        self.grav_data = mujoco.MjData(model)
        self.fk_data = mujoco.MjData(model)
        self.fk_data.qpos[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

        self.phase = 'prone'
        self.target = VE1_PRONE_Q19.copy()
        self.kp = FIXED_KP.copy()
        self.kd = FIXED_KD.copy()
        self.last_floor = 0.6
        self.stats: dict[str, dict] = {}
        self.policy_started_s: float | None = None
        self.entry_target = VE1_STAND_STAGE_Q19.copy()
        self.entry_kp = STAND_KP.copy()
        self.entry_kd = STAND_KD.copy()

        # Rear alignment state
        self._aligned_frames = 0
        self._align_seq = None
        self._align_anchor = None

        # Braking lift state
        self._brake_z0: float | None = None
        self._brake_lift_speed = 0.0
        self._brake_last_rim: float | None = None
        self._brake_plane_fn = None

        # Low-pass filtered common-mode standing sway damper (uses leg encoders only;
        # suppresses the ~0.77 Hz 80 kg rigid-body fore-aft/lateral rocking after stop).
        leg_names = [VE1_ACTOR_JOINT_NAMES[i] for i in VE1_LEG_IDX]
        self._hip_loc = np.array([i for i, n in enumerate(leg_names) if 'hip' in n], dtype=int)
        self._thigh_loc = np.array([i for i, n in enumerate(leg_names) if 'thigh' in n], dtype=int)
        self._calf_loc = np.array([i for i, n in enumerate(leg_names) if 'calf' in n], dtype=int)
        self._sway_qd_lpf = np.zeros(3, dtype=np.float64)
        self._stand_sway_damping = False

    def _hold_arm_gravity(self, sensor: dict, weight: float) -> None:
        """Static inverse-dynamics gravity offset from encoders + IMU gravity only (no world pose)."""
        if weight <= 0.0:
            return
        m, k = self.m, self.grav_data
        g = np.asarray(sensor['gravity_b'], dtype=np.float64)
        down = np.array([0.0, 0.0, -1.0])
        quat = np.r_[1.0 + float(g @ down), np.cross(g, down)]
        norm = float(np.linalg.norm(quat))
        if norm < 1e-6:
            return
        k.qpos[:3] = 0.0
        k.qpos[3:7] = quat / norm
        k.qpos[m.jnt_qposadr[self.adapter.joint_ids19]] = sensor['q']
        k.qvel[:] = 0.0
        mujoco.mj_forward(m, k)
        arm_jids = self.adapter.joint_ids19[VE1_ARM_IDX]
        arm_aids = self.adapter.actuator_ids19[VE1_ARM_IDX]
        tau_g = k.qfrc_bias[m.jnt_dofadr[arm_jids]]
        kp_arm = m.actuator_gainprm[arm_aids, 0]
        self.d.ctrl[arm_aids] += float(weight) * (tau_g / kp_arm)

    def sample(self, phase: str) -> None:
        m, d = self.m, self.d
        old = m.opt.enableflags
        try:
            m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_NATIVECCD
            body = min(mujoco.mj_geomDistance(m, d, self.rod_geom, i, 0.25, None) for i in self.other_geoms)
            floor = mujoco.mj_geomDistance(m, d, self.rod_geom, self.floor_geom, 3.0, None)
        finally:
            m.opt.enableflags = old
        entry = self.stats.setdefault(
            phase, dict(start_s=float(d.time), end_s=float(d.time), samples=0, min_body_m=1.0, min_floor_m=3.0)
        )
        entry['samples'] += 1
        entry['min_body_m'] = min(entry['min_body_m'], float(body))
        entry['min_floor_m'] = min(entry['min_floor_m'], float(floor))
        entry['end_s'] = float(d.time)
        self.last_floor = float(floor)
        check_ve1_tube_clearance(phase, float(body), float(floor))

    def step_50hz(self, target19: np.ndarray, *, policy_legs: bool = False, arm_grav_weight: float = 1.0, after_step=None) -> None:
        """Advance 4 physics substeps (20 ms) with explicit leg PD and implicit arm servos."""
        target = np.asarray(target19, dtype=np.float64).copy()
        target[VE1_ARM_IDX[VE1_LOCKED_ARM_LOCAL]] = 0.0
        for _ in range(4):
            self.adapter.apply_targets(self.d, target)
            if not policy_legs:
                sensor = self.adapter.read_proprioception(self.d)
                self._hold_arm_gravity(sensor, arm_grav_weight)
                legs = VE1_LEG_IDX
                qd_l = sensor['qd'][legs]
                tau_legs = self.kp[legs] * (target[legs] - sensor['q'][legs]) - self.kd[legs] * qd_l
                if self._stand_sway_damping:
                    alpha = float(self.m.opt.timestep) / 0.045
                    self._sway_qd_lpf[0] += alpha * (float(np.mean(qd_l[self._thigh_loc])) - self._sway_qd_lpf[0])
                    self._sway_qd_lpf[1] += alpha * (float(np.mean(qd_l[self._calf_loc])) - self._sway_qd_lpf[1])
                    self._sway_qd_lpf[2] += alpha * (float(np.mean(qd_l[self._hip_loc])) - self._sway_qd_lpf[2])
                    tau_legs[self._thigh_loc] -= 100.0 * self._sway_qd_lpf[0]
                    tau_legs[self._calf_loc] -= 50.0 * self._sway_qd_lpf[1]
                    tau_legs[self._hip_loc] -= 40.0 * self._sway_qd_lpf[2]
                tau_legs = np.clip(
                    tau_legs,
                    -self.adapter.effort_limit19[legs],
                    self.adapter.effort_limit19[legs],
                )
                self.d.ctrl[self.adapter.actuator_ids19[legs]] = tau_legs
            self.constraint.step(self.d)
            self.sample(self.phase)
            if after_step is not None:
                after_step()
        self.display()

    def _move_smooth(
        self,
        phase: str,
        end_q19: np.ndarray,
        duration_s: float,
        *,
        end_kp: np.ndarray | None = None,
        end_kd: np.ndarray | None = None,
        arm_grav_start: float = 1.0,
        arm_grav_end: float = 1.0,
        after_step=None,
    ) -> None:
        self.phase = phase
        start_q = self.target.copy()
        start_kp, start_kd = self.kp.copy(), self.kd.copy()
        goal_kp = start_kp if end_kp is None else end_kp.copy()
        goal_kd = start_kd if end_kd is None else end_kd.copy()
        steps = max(1, int(round(duration_s / 0.02)))
        print(f'[VE1 LIFECYCLE] -> {phase} ({duration_s:.1f}s)', flush=True)
        for idx in range(1, steps + 1):
            u = idx / steps
            self.target = smooth_blend(start_q, end_q19, u)
            self.kp = smooth_blend(start_kp, goal_kp, u)
            self.kd = smooth_blend(start_kd, goal_kd, u)
            gw = arm_grav_start + (arm_grav_end - arm_grav_start) * u
            self.step_50hz(self.target, policy_legs=False, arm_grav_weight=gw, after_step=after_step)

    def _wait_settle(self, phase: str, *, hold_s: float = 0.25, timeout_s: float = 4.0, arm_grav_weight: float = 1.0) -> None:
        self.phase = phase
        quiet_since = None
        t0 = float(self.d.time)
        while True:
            sensor = self.adapter.read_proprioception(self.d)
            quiet = (
                float(np.linalg.norm(sensor['gyro_b'])) < 0.15
                and float(np.max(np.abs(sensor['qd'][VE1_LEG_IDX]))) < 0.30
                and float(sensor['gravity_b'][2]) < -0.92
            )
            if not quiet:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = float(self.d.time)
            if quiet_since is not None and (float(self.d.time) - quiet_since) >= hold_s:
                return
            if float(self.d.time) - t0 > timeout_s:
                print(
                    f'[VE1 LIFECYCLE] {phase} settle timeout ({timeout_s:.1f}s); continuing '
                    f'(gyro={np.linalg.norm(sensor["gyro_b"]):.3f}, leg_qd={np.max(np.abs(sensor["qd"][VE1_LEG_IDX])):.3f})',
                    flush=True,
                )
                return
            self.step_50hz(self.target, policy_legs=False, arm_grav_weight=arm_grav_weight)

    def reset_prone(self) -> None:
        """Place robot gently in verified collision-free prone + stowed arm posture."""
        qids = self.m.jnt_qposadr[self.adapter.joint_ids19]
        self.d.qpos[:7] = [0.0, 0.0, VE1_PRONE_Z_M, 1.0, 0.0, 0.0, 0.0]
        self.d.qpos[qids] = VE1_PRONE_Q19
        self.d.qvel[:] = 0.0
        self.target = VE1_PRONE_Q19.copy()
        self.kp, self.kd = FIXED_KP.copy(), FIXED_KD.copy()
        self.adapter.apply_targets(self.d, self.target)
        mujoco.mj_forward(self.m, self.d)
        self.phase = 'prone'
        self.sample('prone')

    def prepare(self, keys=None) -> None:
        """Execute prone -> stand -> unfold to VE1 high-clearance staging posture."""
        self.reset_prone()
        if keys is not None:
            keys.arm('0', '趴姿初始帧已暂停：按 0 起立（无需回车）。')
            while not keys.take('0'):
                self.display()
        # 1. Stand up with arm safely stowed horizontally over chassis
        self._move_smooth('pre_stand', VE1_PRE_STAND_Q19, 1.0, end_kp=FIXED_KP, end_kd=FIXED_KD, arm_grav_start=1.0, arm_grav_end=1.0)
        self._move_smooth('standing_up', VE1_STAND_STOWED_Q19, 2.5, end_kp=STAND_KP, end_kd=STAND_KD, arm_grav_start=1.0, arm_grav_end=1.0)
        self._wait_settle('stand_settle', hold_s=0.30, timeout_s=3.0, arm_grav_weight=1.0)
        self.phase = 'standing'
        if keys is not None:
            keys.arm('1', '已站稳：按 1 展臂并对准后方视觉焊缝工作位。')
            while not keys.take('1'):
                self.step_50hz(self.target, policy_legs=False, arm_grav_weight=1.0)
        # 2. Unfold arm smoothly from stowed -> VE1 staging pose (fading gravity offset smoothly to match policy servo)
        self._move_smooth('arm_prepare', VE1_STAND_STAGE_Q19, 3.0, end_kp=STAND_KP, end_kd=STAND_KD, arm_grav_start=1.0, arm_grav_end=0.0)
        self._wait_settle('arm_prepare_settle', hold_s=0.25, timeout_s=2.0, arm_grav_weight=0.0)
        print('[VE1 LIFECYCLE] Arm unfolded to high-clearance staging pose; waiting for rear vision lock.', flush=True)

    def align_tick(self, visual: dict, after_step, local_pose) -> bool:
        """Parked-leg 5-DOF active-arm damped IK onto pure-vision rear seam target."""
        was_ready = self.phase == 'ready'
        self.phase = 'rear_work_align'
        status = visual['status']
        sensor = self.adapter.read_proprioception(self.d)
        arm_jids = self.adapter.joint_ids19[VE1_ARM_IDX]
        active_jids = arm_jids[VE1_ACTIVE_ARM_LOCAL]
        active_dofs = self.m.jnt_dofadr[active_jids]

        self.fk_data.qpos[self.m.jnt_qposadr[arm_jids]] = sensor['q'][VE1_ARM_IDX]
        mujoco.mj_kinematics(self.m, self.fk_data)
        mujoco.mj_comPos(self.m, self.fk_data)
        site = self.m.site('tool_tcp').id
        p = self.fk_data.site_xpos[site].copy()
        R = self.fk_data.site_xmat[site].reshape(3, 3)

        target = np.asarray(visual['tool_pose_b'], dtype=np.float64)
        normal = np.asarray(status['ground_plane_b'], dtype=np.float64)[:3]
        offset = target[:3] - p
        lateral = float(np.linalg.norm(offset - normal * float(offset @ normal)))
        # Keep 10 mm vertical cushion (gives ~20 mm floor clearance & ~30 mm rear-camera visibility margin under rod).
        goal = target[:3] + (0.010 + min(0.08, 0.8 * lateral)) * normal
        dr = quaternion_matrix(target[3:]) @ R.T
        angle = Rotation.from_matrix(dr).as_rotvec()

        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.fk_data, jp, jr, site)
        J = np.vstack((jp, 0.35 * jr))[:, active_dofs]
        err = np.r_[goal - p, 0.35 * angle]
        delta5 = J.T @ np.linalg.solve(J @ J.T + (0.04 ** 2) * np.eye(6), err)

        arm_target = self.target[VE1_ARM_IDX].copy()
        arm_q_act = sensor['q'][VE1_ARM_IDX[VE1_ACTIVE_ARM_LOCAL]]
        arm_qd_act = sensor['qd'][VE1_ARM_IDX[VE1_ACTIVE_ARM_LOCAL]]
        # Critically damped differential IK gains (0.0 mm overshoot; prevents rod dipping into rear-camera occlusion).
        step5 = np.clip(0.075 * delta5 - 0.026 * arm_qd_act, -0.012, 0.012)
        lo = self.m.jnt_range[active_jids, 0]
        hi = self.m.jnt_range[active_jids, 1]
        arm_target[VE1_ACTIVE_ARM_LOCAL] = np.clip(arm_target[VE1_ACTIVE_ARM_LOCAL] + step5, lo, hi)
        arm_target[VE1_LOCKED_ARM_LOCAL] = 0.0
        self.target[VE1_ARM_IDX] = arm_target

        dist = float(np.linalg.norm(target[:3] - p))
        target_R = quaternion_matrix(target[3:])
        axis_err = math.acos(float(np.clip(R[:, 0] @ target_R[:, 0], -1.0, 1.0)))
        ang_norm = float(np.linalg.norm(angle))
        direct = bool(status.get('rear_target_directly_observed'))
        seq = status['source_sequence']
        local_pt = local_pose[0] @ np.asarray(status['target_on_measured_plane_b'], dtype=np.float64) + local_pose[1]
        if self._align_anchor is None and direct:
            self._align_anchor = local_pt.copy()
        discrepancy = None if self._align_anchor is None else float(np.linalg.norm(local_pt - self._align_anchor))
        supported = seq in status.get('rear_target_source_sequences', ())
        stable = (
            (direct or (local_pose[2] and supported and discrepancy is not None and discrepancy < 0.025))
            and float(status.get('startup_blend', 1.0)) >= 0.9999
            and dist <= 0.028
            and axis_err < 0.10
            and ang_norm < 0.15
            and float(np.max(np.abs(sensor['qd'][VE1_ARM_IDX]))) < 0.15
        )
        if not stable:
            self._aligned_frames = 0
        elif seq != self._align_seq:
            self._aligned_frames += 1
        self._align_seq = seq
        self.stats['rear_alignment'] = dict(
            error_m=dist,
            axis_error_rad=axis_err,
            axis_pose_error_rad=ang_norm,
            measured_tcp_b=p.tolist(),
            work_target_b=target[:3].tolist(),
            consecutive_frames=self._aligned_frames,
            direct=direct,
            anchor_difference_m=discrepancy,
            source=status.get('rear_target_source'),
        )
        if self._aligned_frames >= 5:
            self.phase = 'ready'
            self.entry_target = self.target.copy()
            self.entry_kp = self.kp.copy()
            self.entry_kd = self.kd.copy()
            if not was_ready:
                print(
                    f'[VE1 LIFECYCLE] Rear visual alignment locked '
                    f'(err={dist*1000:.1f}mm, axis={math.degrees(axis_err):.1f}deg, rot={math.degrees(ang_norm):.1f}deg).',
                    flush=True,
                )
            return True
        self.step_50hz(self.target, policy_legs=False, arm_grav_weight=0.0, after_step=after_step)
        return False

    def prepare_policy_handoff(self, *, duration_s: float = 0.40, after_step=None, on_tick=None) -> None:
        """Torque-continuous pre-policy leg gain ramp (STAND_KP -> POLICY_KP) while parked.

        Brings leg stiffness cleanly to exact RL training gains (160 / 5) before enabling the
        actor, eliminating open-loop target blending / action windup and multi-hundred-Nm torque spikes.
        """
        self.phase = 'policy_handoff'
        sensor = self.adapter.read_proprioception(self.d)
        legs = VE1_LEG_IDX
        park_q = sensor['q'][legs].copy()
        park_tau = self.d.ctrl[self.adapter.actuator_ids19[legs]].copy()
        start_kp, start_kd = self.kp.copy(), self.kd.copy()
        steps = max(1, int(round(duration_s / 0.02)))
        print(f'[VE1 LIFECYCLE] -> policy_handoff ({duration_s:.2f}s torque-continuous Kp ramp -> 160)', flush=True)
        for i in range(1, steps + 1):
            u = i / steps
            self.kp = smooth_blend(start_kp, POLICY_KP, u)
            self.kd = smooth_blend(start_kd, POLICY_KD, u)
            self.target[legs] = park_q + park_tau / self.kp[legs]
            self.step_50hz(self.target, policy_legs=False, arm_grav_weight=0.0, after_step=after_step)
            if on_tick is not None:
                on_tick(i)
        self.kp, self.kd = POLICY_KP.copy(), POLICY_KD.copy()

    def begin_tracking(self) -> None:
        self.phase = 'tracking'
        self.policy_started_s = float(self.d.time)
        self.kp, self.kd = POLICY_KP.copy(), POLICY_KD.copy()
        self.entry_target = self.target.copy()
        self.entry_kp = self.kp.copy()
        self.entry_kd = self.kd.copy()
        print('[VE1 LIFECYCLE] -> tracking (pure-vision 73->19 RL actor direct closed-loop active)', flush=True)

    def blend_tracking_target(self, raw_policy_target19: np.ndarray) -> tuple[np.ndarray, bool]:
        """Direct closed-loop policy authority once pre-policy torque-continuous Kp ramp is complete."""
        self.kp, self.kd = POLICY_KP.copy(), POLICY_KD.copy()
        return raw_policy_target19, True

    def _brake_lift_arm(self, elapsed_s: float, ref_arm7: np.ndarray) -> np.ndarray:
        """Lift welding rod +100 mm smoothly over 0.9 s using encoder-only 5-DOF Jacobian."""
        m, k = self.m, self.fk_data
        arm_jids = self.adapter.joint_ids19[VE1_ARM_IDX]
        active_jids = arm_jids[VE1_ACTIVE_ARM_LOCAL]
        active_dofs = m.jnt_dofadr[active_jids]
        sensor = self.adapter.read_proprioception(self.d)
        k.qpos[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        k.qpos[m.jnt_qposadr[arm_jids]] = sensor['q'][VE1_ARM_IDX]
        mujoco.mj_kinematics(m, k)
        mujoco.mj_comPos(m, k)
        site_id = m.site('tool_tcp').id
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, k, jp, jr, site_id)
        J = np.vstack((jp, 0.30 * jr))[:, active_dofs]
        up = -np.asarray(sensor['gravity_b'], dtype=np.float64)
        p = k.site_xpos[site_id].copy()
        z = float(up @ p)
        if self._brake_z0 is None:
            self._brake_z0 = z
        vz_base = float(up @ np.cross(sensor['gyro_b'], p))
        vz_arm = float(up @ (jp[:, active_dofs] @ sensor['qd'][VE1_ARM_IDX[VE1_ACTIVE_ARM_LOCAL]]))
        vz = vz_arm + vz_base

        def lift_curve(t: float) -> float:
            u = float(np.clip(t / 0.90, 0.0, 1.0))
            return 0.110 * u * u * (3.0 - 2.0 * u)

        dt = 0.02
        feed = (lift_curve(elapsed_s + dt) - lift_curve(elapsed_s)) / dt
        measured = z - self._brake_z0
        # Cancel any downward base-pitch velocity immediately via IMU gyro feedforward so braking never dips.
        pitch_ff = max(0.0, -vz_base)
        speed = float(np.clip(feed + pitch_ff + 5.0 * (lift_curve(elapsed_s) - measured) + 0.35 * (feed - vz), 0.0, 0.30))
        if elapsed_s < 0.25:
            speed = max(speed, 0.10 + pitch_ff)
        plane = self._brake_plane_fn() if self._brake_plane_fn is not None else None
        if plane is not None:
            from vd12_visual_control import cylinder_endface_height
            axis = k.site_xmat[site_id].reshape(3, 3)[:, 0]
            rim = float(plane[:3] @ p + plane[3] - cylinder_endface_height(axis, plane, clearance_m=0.0))
            closing = min(0.0, (rim - self._brake_last_rim) / dt) if self._brake_last_rim is not None else min(0.0, vz)
            self._brake_last_rim = rim
            preview = rim + 0.08 * max(-0.4, closing)
            speed = max(speed, float(np.clip(12.0 * (0.030 - preview), 0.0, 0.30)))

        accel = 6.0 if elapsed_s < 0.25 else 2.5
        self._brake_lift_speed += float(np.clip(speed - self._brake_lift_speed, -accel * dt, accel * dt))
        dz = dt * self._brake_lift_speed
        delta5 = J.T @ np.linalg.solve(J @ J.T + (0.025 ** 2) * np.eye(6), np.r_[dz * up, np.zeros(3)])
        out = ref_arm7.copy()
        out[VE1_ACTIVE_ARM_LOCAL] = np.clip(
            out[VE1_ACTIVE_ARM_LOCAL] + np.clip(delta5, -0.035, 0.035),
            m.jnt_range[active_jids, 0],
            m.jnt_range[active_jids, 1],
        )
        out[VE1_LOCKED_ARM_LOCAL] = 0.0
        return out

    def stop_and_lie_down(
        self,
        last_target19: np.ndarray,
        last_base_cmd: np.ndarray,
        brake_actor_fn,
        *,
        brake_plane_fn=None,
        sample_motion_fn=None,
        rl_arm_brake: bool = False,
        brake_lift_z_m: float = 0.040,
    ) -> None:
        """Execute braking -> return_stand -> raise/stow arm -> lie down to prone.

        When ``rl_arm_brake=True`` (used for VF3 decoupled closed-loop policies), the RL actor
        keeps full closed-loop authority over BOTH legs and arm during deceleration (gently
        raising the closed-loop vertical target by ``brake_lift_z_m`` along IMU up), avoiding
        the open-loop arm-override observation mismatch that induces roll sway. Legs then hand
        off to ``STOP_STAND_KP`` while holding the arm steady before raising the arm to staging.
        """
        self._brake_z0 = None
        self._brake_lift_speed = 0.0
        self._brake_last_rim = None
        self._brake_plane_fn = brake_plane_fn

        # 1. Braking (1.8 s): ramp velocity cmd to 0 smoothly over 1.1 s, then hold 0.0.
        self.phase = 'braking_init'
        self._stand_sway_damping = False
        self.kp, self.kd = POLICY_KP.copy(), POLICY_KD.copy()
        arm_ref = last_target19[VE1_ARM_IDX].copy()
        base_v0 = np.asarray(last_base_cmd, dtype=np.float64).copy()
        brake_steps = int(round(1.8 / 0.02))
        q_eq_hist: list[np.ndarray] = []
        tau_eq_hist: list[np.ndarray] = []
        if rl_arm_brake:
            print(
                f'[VE1 LIFECYCLE] -> braking (RL closed-loop decel + gentle +{brake_lift_z_m*1000:.0f} mm lift)',
                flush=True,
            )
        else:
            print('[VE1 LIFECYCLE] -> braking (decelerating + lifting rod +110 mm)', flush=True)
        for i in range(1, brake_steps + 1):
            elapsed = i * 0.02
            if elapsed >= 0.30:
                self.phase = 'braking'
            v_scale = max(0.0, 1.0 - elapsed / 1.10)
            cmd_b = base_v0 * (v_scale * v_scale * (3.0 - 2.0 * v_scale))
            if rl_arm_brake:
                u_lift = min(1.0, elapsed / 1.10)
                lift_z = float(brake_lift_z_m) * (u_lift * u_lift * (3.0 - 2.0 * u_lift))
                goal = brake_actor_fn(cmd_b, lift_z)
            else:
                goal = brake_actor_fn(cmd_b)
                arm_ref = self._brake_lift_arm(elapsed, arm_ref)
                goal[VE1_ARM_IDX] = arm_ref
            self.target = goal
            upd = sample_motion_fn if (brake_plane_fn is not None and brake_plane_fn() is not None) else None
            self.step_50hz(self.target, policy_legs=True, arm_grav_weight=0.0, after_step=upd)
            if rl_arm_brake and elapsed >= 1.40:
                s_eq = self.adapter.read_proprioception(self.d)
                q_eq_hist.append(s_eq['q'][VE1_LEG_IDX].copy())
                tau_eq_hist.append(
                    self.d.ctrl[self.adapter.actuator_ids19[VE1_LEG_IDX]].copy()
                    + POLICY_KD[VE1_LEG_IDX] * s_eq['qd'][VE1_LEG_IDX]
                )

        # 1b. Wait briefly (typically 0.02-0.4 s, up to 1.6 s) for a quiet, balanced 4-foot stance
        # using real FootLoadSensors + encoders + IMU gyro (zero privileged info).
        for j in range(1, 81):
            loads = self.loads.read(self.d)
            sensor_b = self.adapter.read_proprioception(self.d)
            total_load = float(np.sum(loads))
            leg_qd_max = float(np.max(np.abs(sensor_b['qd'][VE1_LEG_IDX])))
            gyro_norm = float(np.linalg.norm(sensor_b['gyro_b']))
            if j <= 45:
                qd_lim = 0.40 if rl_arm_brake else 0.70
                gyro_lim = 0.20 if rl_arm_brake else 0.25
                quiet_4foot = (
                    bool(np.all(loads > 80.0))
                    and 720.0 <= total_load <= 1050.0
                    and leg_qd_max < qd_lim
                    and gyro_norm < gyro_lim
                )
            elif j <= 65:
                quiet_4foot = bool(np.all(loads > 40.0)) and gyro_norm < 0.35
            else:
                quiet_4foot = bool(np.all(loads > 10.0)) and gyro_norm < 0.55
            if quiet_4foot:
                break
            if rl_arm_brake:
                goal = brake_actor_fn(np.zeros(3, dtype=np.float64), float(brake_lift_z_m))
            else:
                goal = brake_actor_fn(np.zeros(3, dtype=np.float64))
                goal[VE1_ARM_IDX] = arm_ref
            self.target = goal
            self.step_50hz(self.target, policy_legs=True, arm_grav_weight=0.0)
            if rl_arm_brake:
                s_eq = self.adapter.read_proprioception(self.d)
                q_eq_hist.append(s_eq['q'][VE1_LEG_IDX].copy())
                tau_eq_hist.append(
                    self.d.ctrl[self.adapter.actuator_ids19[VE1_LEG_IDX]].copy()
                    + POLICY_KD[VE1_LEG_IDX] * s_eq['qd'][VE1_LEG_IDX]
                )

        min_brake_floor = 0.015 if rl_arm_brake else 0.030
        if self.last_floor < min_brake_floor:
            raise RuntimeError(
                f'braking: insufficient rod floor clearance ({self.last_floor*1000:.1f} mm < {min_brake_floor*1000:.0f} mm)'
            )

        # 2. Return to damped standing PD:
        # In rl_arm_brake mode, hold the time-averaged 4-foot static equilibrium posture & support
        # torque (last 0.4 s of calm RL standing) + low-pass common-mode sway damping so the 80 kg
        # chassis never drops or excites the 0.77 Hz rigid-body fore-aft rocking oscillation.
        self.phase = 'return_stand'
        sensor = self.adapter.read_proprioception(self.d)
        legs = VE1_LEG_IDX
        arm_start = self.target[VE1_ARM_IDX].copy()
        if rl_arm_brake and len(q_eq_hist) >= 5:
            stop_q = np.mean(q_eq_hist[-20:], axis=0)
            stop_bias0 = np.mean(tau_eq_hist[-20:], axis=0)
            self._sway_qd_lpf[:] = 0.0
            self._stand_sway_damping = True
        else:
            stop_q = sensor['q'][legs].copy()
            stop_bias0 = self.d.ctrl[self.adapter.actuator_ids19[legs]].copy() + POLICY_KD[legs] * sensor['qd'][legs]
            self._stand_sway_damping = False
        ret_dur = 1.00 if rl_arm_brake else 1.20
        ret_steps = int(round(ret_dur / 0.02))
        print('[VE1 LIFECYCLE] -> return_stand (damped torque-continuous handoff to symmetric stand)', flush=True)
        for i in range(1, ret_steps + 1):
            u = i / ret_steps
            self.kp = smooth_blend(POLICY_KP, STOP_STAND_KP, u)
            self.kd = smooth_blend(POLICY_KD, STOP_STAND_KD, u)
            if rl_arm_brake:
                q_nom = stop_q
                bias = stop_bias0
                self.target[legs] = q_nom + bias / self.kp[legs]
                self.target[VE1_ARM_IDX] = arm_start
                gw = 0.0
            else:
                q_nom = smooth_blend(stop_q, VE1_STAND_STAGE_Q19[legs], u)
                bias = smooth_blend(stop_bias0, np.zeros_like(stop_bias0), u)
                self.target[legs] = q_nom + bias / self.kp[legs]
                self.target[VE1_ARM_IDX] = smooth_blend(arm_start, VE1_ARM_STAGE_Q7, u)
                gw = 0.8 * u
            self.step_50hz(self.target, policy_legs=False, arm_grav_weight=gw)
        self._wait_settle('return_stand_settle', hold_s=0.25, timeout_s=2.0, arm_grav_weight=(0.0 if rl_arm_brake else 0.8))

        # 3. Raise arm to staging pose -> horizontally stow over chassis -> settle
        if rl_arm_brake:
            stand_stage_hold = self.target.copy()
            stand_stage_hold[VE1_ARM_IDX] = VE1_ARM_STAGE_Q7
            stand_stowed_hold = self.target.copy()
            stand_stowed_hold[VE1_ARM_IDX] = VE1_ARM_STOWED_Q7
            self._move_smooth('arm_raise_stage', stand_stage_hold, 1.2, end_kp=STOP_STAND_KP, end_kd=STOP_STAND_KD, arm_grav_start=0.0, arm_grav_end=0.8)
            self._move_smooth('arm_stow', stand_stowed_hold, 2.6, end_kp=STOP_STAND_KP, end_kd=STOP_STAND_KD, arm_grav_start=0.8, arm_grav_end=1.0)
            self._wait_settle('arm_stow_settle', hold_s=0.25, timeout_s=2.0, arm_grav_weight=1.0)
            self._stand_sway_damping = False
        else:
            self._move_smooth('arm_raise_stage', VE1_STAND_STAGE_Q19, 0.6, end_kp=STOP_STAND_KP, end_kd=STOP_STAND_KD, arm_grav_start=0.8, arm_grav_end=0.8)
            self._move_smooth('arm_stow', VE1_STAND_STOWED_Q19, 2.6, end_kp=STOP_STAND_KP, end_kd=STOP_STAND_KD, arm_grav_start=0.8, arm_grav_end=1.0)
            self._wait_settle('arm_stow_settle', hold_s=0.25, timeout_s=2.0, arm_grav_weight=1.0)

        # 4. Lie down smoothly with higher support stiffness during crouch (eliminates lowering roll)
        self._move_smooth('lowering_pre', VE1_PRE_STAND_Q19, 2.5, end_kp=LOWER_KP, end_kd=LOWER_KD, arm_grav_start=1.0, arm_grav_end=1.0)
        self._move_smooth('lowering_prone', VE1_PRONE_Q19, 2.0, end_kp=FIXED_KP, end_kd=FIXED_KD, arm_grav_start=1.0, arm_grav_end=1.0)
        self.phase = 'idle'
        for _ in range(15):
            self.step_50hz(VE1_PRONE_Q19, policy_legs=False, arm_grav_weight=1.0)
        print('[VE1 LIFECYCLE] -> idle (safely stowed and prone)', flush=True)

    def save(self) -> None:
        (self.output / 'lifecycle.json').write_text(json.dumps(self.stats, indent=2), encoding='utf-8')

#!/usr/bin/env python3
"""Verify Z1 joint torques in MuJoCo across the REAL full sequence:
  - --mode unfold: Prone -> full STAND_KP get-up -> 5s unfold -> hold -> 5s retract -> prone
  - --mode walk:   Prone -> full STAND_KP get-up -> 5s full unfold to working seam pose
                   -> 1s stationary confirmation -> VD22 model_5000 walking (10s @ 0.20 m/s)
  - --mode all:    Headless comparison (no limiter vs software limiter [25,46,25,25,25,25] Nm)

Add --viewer to watch the 3D MuJoCo animation in real time.
"""
import argparse
import math
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import mujoco
import torch

ROOT = Path('/home/dong/rl_sar_b2_z1')
sys.path[:0] = [
    str(ROOT / 'scripts'),
    str(ROOT / 'scripts/vision'),
    str(ROOT / 'deployment/vd22_real'),
    str(ROOT / 'deployment/vd2_real/python'),
]

import play_vd12_mujoco as legacy
import vd22_mujoco_gait as backend
from vd1_mujoco_scene import build_scene
from vd1_mujoco_contract import VD1MujocoAdapter
from vd1_mujoco_velocity_impulse import VelocityImpulseConstraints
from arm_preparation import WORK_HOVER
from control import (ARM, LEGS, STAND, PRE_STAND, FIXED_KP, FIXED_KD,
                     STAND_KP, STAND_KD, POLICY_KP, POLICY_KD, blend)

POLICY_PATH = ROOT / 'outputs/vd22_v12_visual_walk_r7e_20261124/policy.pt'
if not POLICY_PATH.exists():
    POLICY_PATH = sorted(ROOT.glob('outputs/vd22_v12_visual_walk_*/policy.pt'))[-1]


class SoftwareTorqueLimiter:
    """Exact mirror of ReferenceUnfold::step 500 Hz software torque-ceiling logic."""
    def __init__(self, entry, lower, upper, tau_cap, kp_phys, kd_phys=5.8,
                 slew=1.2, error_clamp=(0.32, 0.32, 0.15, 0.186, 0.133, 0.2)):
        self.entry = np.asarray(entry, float).copy()
        self.ref = self.entry.copy()
        self.lo = np.minimum(lower, self.entry)
        self.hi = np.maximum(upper, self.entry)
        self.tau_cap = np.asarray(tau_cap, float)
        self.kp_phys = np.asarray(kp_phys, float)
        self.kd_phys = float(kd_phys)
        self.slew = float(slew)
        self.error_clamp = np.asarray(error_clamp, float)

    def step(self, desired, measured, measured_qd, measured_tau, dt):
        for i in range(6):
            pd_lo = measured[i] + (-self.tau_cap[i] + self.kd_phys * measured_qd[i]) / self.kp_phys[i]
            pd_hi = measured[i] + ( self.tau_cap[i] + self.kd_phys * measured_qd[i]) / self.kp_phys[i]
            lo_i = max(self.lo[i], measured[i] - self.error_clamp[i], pd_lo)
            hi_i = min(self.hi[i], measured[i] + self.error_clamp[i], pd_hi)
            tgt = measured[i] if lo_i > hi_i else float(np.clip(desired[i], lo_i, hi_i))
            nxt = self.ref[i] + float(np.clip(tgt - self.ref[i], -self.slew * dt, self.slew * dt))
            if abs(measured_tau[i]) > self.tau_cap[i]:
                excess = abs(measured_tau[i]) - self.tau_cap[i]
                backoff = min(self.slew * dt, 0.5 * excess / self.kp_phys[i])
                if measured_tau[i] > 0.0:
                    nxt = min(nxt, self.ref[i] - backoff)
                else:
                    nxt = max(nxt, self.ref[i] + backoff)
            self.ref[i] = float(np.clip(nxt, self.lo[i], self.hi[i]))
        return self.ref.copy()


def build_model(extra_mass_kg=0.0, light_bg=False):
    cache = Path(tempfile.mkdtemp(prefix='vd22_z1_tau_', dir='/dev/shm'))
    scene = build_scene(0.0, cache, timestep=0.005, tool_markers=False,
                        road_surface='tape', robot_version='vd13', light_background=light_bg)
    m = mujoco.MjModel.from_xml_path(str(scene))
    if extra_mass_kg > 0.0:
        m.body_mass[m.body('link06').id] += extra_mass_kg
    return m


def apply_custom_leg_pd(d, ad, target18, leg_kp, leg_kd):
    """Apply explicit leg PD gains (e.g. STAND_KP=450/675) and arm position target."""
    ad.apply_targets(d, target18)
    x = ad.read_proprioception(d)
    tau_legs = leg_kp[LEGS] * (target18[LEGS] - x['q'][LEGS]) - leg_kd[LEGS] * x['qd'][LEGS]
    d.ctrl[ad.actuator_ids18[LEGS]] = np.clip(tau_legs, -ad.effort_limit18[LEGS], ad.effort_limit18[LEGS])


def solve_urdf_work_pose(m, ad, base_z=0.525, rim_clearance=0.035):
    """Solve collision-free MuJoCo arm angles for the exact VD22 working seam pose
    (x=-0.95, y=0, pitch=pi/2-0.45, rim clearance 35 mm above floor)."""
    fk = mujoco.MjData(m)
    fk.qpos[:7] = [0.0, 0.0, base_z, 1.0, 0.0, 0.0, 0.0]
    ids = ad.joint_ids18[ARM]
    qids = m.jnt_qposadr[ids]
    dofs = m.jnt_dofadr[ids]
    lo, hi = m.jnt_range[ids, 0], m.jnt_range[ids, 1]
    q_arm = np.array([0.0, 1.50, -1.50, 0.55, 0.0, 0.0])
    site = m.site('tool_tcp').id
    desired_q_b = backend.shared.quaternion_from_euler_xyz(0.0, backend.shared.PITCH, math.pi)
    desired_R = backend.shared.quaternion_matrix(desired_q_b)
    tip_z = backend.shared.tube_tip_height(desired_R[2, 0], rim_clearance)
    goal_p = np.array([-0.95, 0.0, tip_z])
    from scipy.spatial.transform import Rotation
    for _ in range(120):
        fk.qpos[qids] = q_arm
        mujoco.mj_kinematics(m, fk)
        mujoco.mj_comPos(m, fk)
        p = fk.site_xpos[site]
        R = fk.site_xmat[site].reshape(3, 3)
        rot_err = Rotation.from_matrix(desired_R @ R.T).as_rotvec()
        err = np.r_[goal_p - p, 0.4 * rot_err]
        if np.linalg.norm(goal_p - p) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
            break
        Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, fk, Jp, Jr, site)
        J = np.vstack([Jp, 0.4 * Jr])[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        q_arm = np.clip(q_arm + 0.35 * dq, lo, hi)
    return q_arm


def stand_up_from_prone(m, d, ad, constraint, stowed_arm, viewer=None):
    """Run the exact r7c prone -> pre_stand(1s, ramp STAND_KP) -> standing_up(2s) -> settle(1s)."""
    qids = m.jnt_qposadr[ad.joint_ids18]
    prone = STAND.copy()
    prone[:8] = [0.294, -0.285, 0.286, -0.289, 1.214, 1.212, 1.211, 1.212]
    prone[9:13] = [-2.803, -2.804, -2.790, -2.800]
    prone[ARM] = stowed_arm
    d.qpos[0:3] = [0.0, 0.0, 0.1174]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[qids] = prone
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    apply_custom_leg_pd(d, ad, prone, FIXED_KP, FIXED_KD)

    pre = PRE_STAND.copy(); pre[ARM] = stowed_arm
    st = STAND.copy(); st[ARM] = stowed_arm
    # 1) pre_stand 1.0 s: ramp FIXED_KP -> STAND_KP while tucking legs on floor (r7c!)
    for k in range(200):
        f = k / 200.0
        tgt = prone + (pre - prone) * f
        kp = blend(FIXED_KP, STAND_KP, f)
        kd = blend(FIXED_KD, STAND_KD, f)
        apply_custom_leg_pd(d, ad, tgt, kp, kd)
        constraint.step(d)
        if viewer is not None and k % 4 == 0:
            if not viewer.is_running():
                return prone
            viewer.sync(); time.sleep(0.018)
    # 2) standing_up 2.0 s at full STAND_KP = 450/675, STAND_KD = 15
    for k in range(400):
        f = k / 400.0
        tgt = pre + (st - pre) * f
        apply_custom_leg_pd(d, ad, tgt, STAND_KP, STAND_KD)
        constraint.step(d)
        if viewer is not None and k % 4 == 0:
            if not viewer.is_running():
                return prone
            viewer.sync(); time.sleep(0.018)
    # 3) stand_settle 1.0 s hold at full STAND_KP
    for k in range(200):
        apply_custom_leg_pd(d, ad, st, STAND_KP, STAND_KD)
        constraint.step(d)
        if viewer is not None and k % 4 == 0:
            if not viewer.is_running():
                return prone
            viewer.sync(); time.sleep(0.018)
    return prone


def run_sequence(*, mode, duration=10.0, extra_mass_kg=0.0, mid_j4=0.0,
                 tau_cap=(24., 46., 24., 24., 24., 24.),
                 use_limiter=True, viewer_on=False, label=''):
    m = build_model(extra_mass_kg=extra_mass_kg, light_bg=viewer_on)
    ad = VD1MujocoAdapter(m, physx_implicit_position=True)
    constraint = VelocityImpulseConstraints(m, ad.joint_ids18, ad.velocity_limit18)
    guard = backend.MujocoGunGeometryGuard(m)
    qids = m.jnt_qposadr[ad.joint_ids18]
    dofs = m.jnt_dofadr[ad.joint_ids18]
    lo = np.array([m.jnt_range[ad.joint_ids18[i], 0] for i in ARM])
    hi = np.array([m.jnt_range[ad.joint_ids18[i], 1] for i in ARM])
    base, tcp = m.body('base_link').id, m.site('tool_tcp').id

    d = mujoco.MjData(m)
    # Compact collision-free stowed pose matching vd22_lifecycle.py
    stowed = np.array([0.0, 0.30, -0.30, 0.0, 0.0, 0.0])

    viewer = None
    if viewer_on:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(m, d)
        with viewer.lock():
            backend.shared.configure_camera(viewer.cam, np.array([0.0, 0.0, 0.5]))

    try:
        # Phase 1: Stand ALL THE WAY UP from prone with full STAND_KP=450/675!
        prone = stand_up_from_prone(m, d, ad, constraint, stowed, viewer=viewer)
        stand_z = float(d.xpos[base][2])
        R0 = d.xmat[base].reshape(3, 3)
        pitch_deg = math.degrees(math.atan2(-R0[2, 0], math.hypot(R0[0, 0], R0[1, 0])))
        if viewer_on:
            print(f"  [standing] base_z={stand_z:.3f}m, pitch={pitch_deg:+.2f}deg (fully stood up!)")

        # Solve exact MuJoCo collision-free working pose (gun 35 mm above ground at x=-0.95)
        # and compensate static kp=160 gravity droop so the loaded gun neither hits tail nor floor!
        work_arm = solve_urdf_work_pose(m, ad, base_z=stand_z, rim_clearance=0.035)
        fk_g = mujoco.MjData(m); fk_g.qpos[:] = d.qpos[:]; fk_g.qpos[qids[ARM]] = work_arm; fk_g.qvel[:] = 0.0
        mujoco.mj_forward(m, fk_g)
        work_cmd = np.clip(work_arm + fk_g.qfrc_bias[dofs[ARM]] / 160.0, lo, hi)
        # Start limiter from the active stowed command (NOT sagged q) so j3 never drops into tail_link!
        limiter = SoftwareTorqueLimiter(stowed, lo, hi, tau_cap,
                                        kp_phys=np.full(6, 160.0), kd_phys=5.8, slew=1.2)
        mid = np.array([0.0, 0.0, 0.0, mid_j4, 0.0, 0.0])
        gun_geom = m.geom('link06_collision_0').id
        floor_geom = m.geom('tape_ground_contact').id

        def move_arm(start_cmd, goal_cmd, dur, seg_name, hold_s=1.0):
            steps = int(round(dur / m.opt.timestep))
            hold_steps = int(round(hold_s / m.opt.timestep))
            max_tau = np.zeros(6); i2t = np.zeros(6); over27 = np.zeros(6)
            min_clr = 999.0; min_floor = 999.0; non_foot_hits = 0
            for k in range(steps + hold_steps):
                u = min(1.0, k / max(1, steps))
                s = u * u * (3.0 - 2.0 * u)
                desired = start_cmd + (goal_cmd - start_cmd) * s + mid * (math.sin(math.pi * u) ** 2)
                q_arm = d.qpos[qids[ARM]]
                qd_arm = d.qvel[dofs[ARM]]
                tau_meas = d.actuator_force[ad.actuator_ids18[ARM]]
                ref = limiter.step(desired, q_arm, qd_arm, tau_meas, m.opt.timestep) if use_limiter else desired
                cmd = STAND.copy(); cmd[ARM] = ref
                apply_custom_leg_pd(d, ad, cmd, STAND_KP, STAND_KD)
                constraint.step(d)
                tau = d.actuator_force[ad.actuator_ids18[ARM]]
                max_tau = np.maximum(max_tau, np.abs(tau))
                i2t += (tau ** 2) * m.opt.timestep
                over27 += (np.abs(tau) >= 27.0) * m.opt.timestep
                min_clr = min(min_clr, guard.evaluate(d)['minimum_clearance_lower_bound_m'])
                min_floor = min(min_floor, mujoco.mj_geomDistance(m, d, gun_geom, floor_geom, 2.0, None))
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    n1 = m.geom(c.geom1).name or ''
                    n2 = m.geom(c.geom2).name or ''
                    if 'foot' not in n1 and 'foot' not in n2:
                        non_foot_hits += 1
                if viewer is not None and k % 4 == 0:
                    if not viewer.is_running():
                        break
                    viewer.sync(); time.sleep(0.018)
            end_err = float(np.max(np.abs(d.qpos[qids[ARM]] - goal_cmd)))
            ok = (non_foot_hits == 0 and min_clr > 0.0 and
                  max(max_tau[0], max_tau[2], max_tau[3], max_tau[4], max_tau[5]) < 27.0 and max_tau[1] < 48.0)
            print(f"  [{label:28s}] {seg_name:7s} {'PASS(<27)' if ok else 'OVER/HIT '} | "
                  f"z={d.xpos[base][2]:.3f}m pitch={pitch_deg:+.1f}deg hits={non_foot_hits} "
                  f"floor={min_floor*1000:4.1f}mm body={min_clr*1000:4.1f}mm | "
                  f"peak|tau|={[round(x,1) for x in max_tau]} | j3_I2t={i2t[2]:5.0f}")
            return max_tau

        # Phase 2: Complete 5 s unfold from active stowed cmd -> gravity-compensated work_cmd + 1.0 s hold!
        move_arm(stowed, work_cmd, 5.0, 'unfold', hold_s=1.0)

        if mode == 'unfold':
            # Phase 3a: Retract 5 s back to stowed + 3 s smooth lower to prone
            move_arm(limiter.ref.copy() if use_limiter else work_cmd, stowed, 5.0, 'retract', hold_s=0.5)
            st_cur = d.qpos[qids].copy()
            for k in range(600):
                f = k / 600.0
                tgt = blend(st_cur, prone, f)
                kp = blend(STAND_KP, FIXED_KP, f)
                kd = blend(STAND_KD, FIXED_KD, f)
                apply_custom_leg_pd(d, ad, tgt, kp, kd)
                constraint.step(d)
                if viewer is not None and k % 4 == 0:
                    if not viewer.is_running():
                        break
                    viewer.sync(); time.sleep(0.018)
            return

        # Phase 3b: ONLY AFTER arm is 100% unfolded & settled, start VD22 model_5000 walking!
        actor = torch.jit.load(str(POLICY_PATH), map_location='cpu').eval()
        default = backend.shared.default_position()
        ad.default_q18 = default.copy()
        start_p = d.site_xpos[tcp].copy()
        start_q = d.xquat[base].copy()
        # Capture actual unfolded TCP world quaternion so hold_command has zero jump!
        from scipy.spatial.transform import Rotation
        tcp_mat_w = d.site_xmat[tcp].reshape(3, 3)
        q_xyzw = Rotation.from_matrix(tcp_mat_w).as_quat()
        start_tcp_q_w = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        seam = backend.shared.straight_world_seam(d.xpos[base], d.xquat[base], 0.20, duration)

        walk_limiter = SoftwareTorqueLimiter(d.qpos[qids[ARM]], lo, hi, tau_cap,
                                             kp_phys=np.full(6, 160.0), kd_phys=5.8, slew=3.0)
        prev = np.zeros(18, dtype=np.float32)
        target = d.qpos[qids].copy()
        entry_target = target.copy()
        max_tau = np.zeros(6); i2t = np.zeros(6); over27 = np.zeros(6)
        min_clr = 999.0; start_x = d.xpos[base][0]; fell = False
        ticks = round(duration / 0.005)
        for tick in range(ticks):
            t_walk = tick * 0.005
            if tick % 4 == 0:
                sensor = ad.read_proprioception(d)
                if sensor['gravity_b'][2] > -0.7 or d.xpos[base][2] < 0.25:
                    fell = True; break
                pose, _, blend_w = backend.hold_command(d.xpos[base], d.xquat[base], start_p, start_tcp_q_w, t_walk)
                cmd_b, _ = backend.shared.ideal_front_command(d.xpos[base], d.xquat[base], seam, 0.20)
                # 2 s velocity ramp starting only AFTER full unfold!
                cmd_b *= min(1.0, t_walk / 2.0)
                obs = backend.shared.actor_observation(cmd_b, pose, sensor, default, prev)
                with torch.inference_mode():
                    action = actor(torch.from_numpy(obs).unsqueeze(0)).numpy()[0]
                prev = action.copy()
                raw_target = legacy.processed_joint_target(default, action)
                # Smooth 1 s entry blend from unfolded stand target to actor target (matches Session.actor_target)
                target = blend(entry_target, raw_target, t_walk / 1.0)
            cmd = target.copy()
            if use_limiter:
                cmd[ARM] = walk_limiter.step(target[ARM], d.qpos[qids[ARM]], d.qvel[dofs[ARM]],
                                             d.actuator_force[ad.actuator_ids18[ARM]], 0.005)
            # Smooth 1 s gain transition STAND_KP(450/675) -> POLICY_KP(160/5) (matches Session.policy_gains)
            leg_kp = blend(STAND_KP, POLICY_KP, t_walk / 1.0)
            leg_kd = blend(STAND_KD, POLICY_KD, t_walk / 1.0)
            apply_custom_leg_pd(d, ad, cmd, leg_kp, leg_kd)
            constraint.step(d)
            tau = d.actuator_force[ad.actuator_ids18[ARM]]
            max_tau = np.maximum(max_tau, np.abs(tau))
            i2t += (tau ** 2) * 0.005
            over27 += (np.abs(tau) >= 27.0) * 0.005
            min_clr = min(min_clr, guard.evaluate(d)['minimum_clearance_lower_bound_m'])
            if viewer is not None and tick % 4 == 0:
                if not viewer.is_running():
                    break
                with viewer.lock():
                    viewer.cam.lookat[:] = d.xpos[base]
                viewer.sync(); time.sleep(0.018)
        dist = d.xpos[base][0] - start_x
        rms = np.sqrt(i2t / max(0.005, (tick + 1) * 0.005))
        ok = (not fell and max(max_tau[0], max_tau[2], max_tau[3], max_tau[4], max_tau[5]) < 27.0 and max_tau[1] < 48.0)
        print(f"  [{label:28s}] walk    {'PASS(<27)' if ok else 'OVER     '} | "
              f"dist={dist:.2f}m fell={fell} min_clr={min_clr*1000:5.1f}mm | "
              f"peak|tau|={[round(x,1) for x in max_tau]} | rms|tau|={[round(x,1) for x in rms]} | "
              f"single>=27s={[round(over27[i],2) for i in (0,2,3,4,5)]}")
    finally:
        if viewer is not None:
            viewer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('unfold', 'walk', 'all'), default='all')
    p.add_argument('--extra-mass', type=float, default=0.0, help='Extra gun+fixture mass in kg (e.g. 0.6)')
    p.add_argument('--mid-j4', type=float, default=0.0, help='Optional wrist mid-curve pitch offset in rad (e.g. 0.55)')
    p.add_argument('--duration', type=float, default=10.0, help='Walk duration in seconds')
    p.add_argument('--viewer', action='store_true', help='Launch interactive MuJoCo 3D viewer')
    args = p.parse_args()

    if args.viewer:
        run_sequence(mode=('walk' if args.mode == 'all' else args.mode),
                     duration=args.duration, extra_mass_kg=args.extra_mass,
                     mid_j4=args.mid_j4, use_limiter=True, viewer_on=True,
                     label=f'viewer_{args.mode}')
        return

    if args.mode in ('unfold', 'all'):
        print("=== 1. FULL PRONE -> STAND (450/675) -> 5s UNFOLD -> 5s RETRACT -> PRONE ===")
        run_sequence(mode='unfold', extra_mass_kg=0.0, mid_j4=0.0, use_limiter=False, label='2.93kg_no_limiter')
        run_sequence(mode='unfold', extra_mass_kg=0.0, mid_j4=0.0, use_limiter=True,  label='2.93kg_sw_cap25')
        run_sequence(mode='unfold', extra_mass_kg=0.6, mid_j4=0.0, use_limiter=False, label='heavy+0.6kg_no_limiter')
        run_sequence(mode='unfold', extra_mass_kg=0.6, mid_j4=0.0, use_limiter=True,  label='heavy+0.6kg_sw_cap25')

    if args.mode in ('walk', 'all'):
        print("\n=== 2. FULL PRONE -> STAND -> 5s COMPLETE UNFOLD -> 1s HOLD -> 10s WALK ===")
        run_sequence(mode='walk', duration=args.duration, extra_mass_kg=0.0, use_limiter=False, label='2.93kg_no_limiter')
        run_sequence(mode='walk', duration=args.duration, extra_mass_kg=0.0, use_limiter=True,  label='2.93kg_sw_cap25')
        run_sequence(mode='walk', duration=args.duration, extra_mass_kg=0.6, use_limiter=True,  label='heavy+0.6kg_sw_cap25')


if __name__ == '__main__':
    main()

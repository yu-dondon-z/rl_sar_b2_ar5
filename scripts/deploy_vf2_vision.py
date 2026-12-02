#!/usr/bin/env python3
"""VF2 (B2 + ROKAE AR5 19-DOF) MuJoCo deployment driven strictly by rendered dual-camera vision.

Simulation only. Commands [vx, 0, wz] and 8D PI point-to-line closed-loop observations
([5*e_perp_h, t_xy_h, 10*I_t] in gravity-aligned horizontal frame H) are obtained EXCLUSIVELY
from rendered 640x480 front RGB, rear aligned RGB-D through RHANet segmentation, 7-DOF
encoder FK + gun self-exclusion, onboard IMU gravity de-tilting, and leg/IMU motion compensation.
Zero privileged world pose or ground-truth road coordinates ever enter perception or control.
"""
from __future__ import annotations

import argparse
from collections import deque
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
VISION_ROOT = ROOT / 'scripts/vision'
RHANET_ROOT = VISION_ROOT / 'rhacracknet'
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(VISION_ROOT))
sys.path.insert(0, str(RHANET_ROOT))

from deploy_vd12_vision import (
    DETECTOR,
    capture_clock_ages,
    control_steps,
    rear_support_wait_can_step,
    update_sensor_scene,
    visual_packet,
)
import diagnose_vd11_gait as shared
import play_vd12_mujoco as checked
from ve1_mujoco_scene import (
    VE1_ACTOR_JOINT_NAMES,
    VE1_TCP_POS_IN_LINK7,
    VE1_URDF_PATH,
    VE1_WORK_DISTANCE_M,
    build_ve1_scene,
    validate_ve1_model,
    ve1_tape_profile,
)
from vf2_mujoco_contract import (
    VE1_ARM_INDICES,
    VE1_DEFAULT_Q19,
    VE1_FEET,
    VE1GunGeometryGuard,
    VE1MujocoAdapter,
    VF2ClosedLoopObserver,
    VF2_DEFAULT_CHECKPOINT,
    VF2_OBS_DIM,
    build_vf2_actor_observation,
    load_vf2_actor,
    validate_vf2_checkpoint,
    ve1_encoder_tcp_pose,
    ve1_processed_joint_target,
)

VE1_ILLEGAL_BODY_RE = re.compile(
    r'base_link|.*_hip|.*_thigh|.*_calf|ar5_base|ar5_link[1-6]|'
    r'helios16_link|ar5_control_box_link|b2_user_interface_link'
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='VF2 (B2+ROKAE AR5): rendered front RGB + rear RGB-D -> RHANet -> 74-to-19 PI closed-loop actor.'
    )
    parser.add_argument('--checkpoint', type=Path, default=VF2_DEFAULT_CHECKPOINT)
    parser.add_argument(
        '--duration', type=float, default=0.0,
        help='Simulation duration in seconds (0 = continuous until stopped; positive = timed run on 20 ms grid).',
    )
    parser.add_argument('--speed', type=float, default=0.20)
    parser.add_argument(
        '--curvature', type=float, default=0.50,
        help='Rendered tape road peak curvature in [0.0, 1.0] 1/m (default 0.50).',
    )
    parser.add_argument('--road-seed', type=int, default=42, help='Deterministic seed for rendered curved road.')
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--viewer', dest='viewer', action='store_true', default=True, help='Open MuJoCo viewer (default).')
    display.add_argument('--headless', dest='viewer', action='store_false', help='Run without MuJoCo viewer.')
    vw = parser.add_mutually_exclusive_group()
    vw.add_argument('--vision-window', dest='vision_window', action='store_true', default=True, help='Show OpenCV perception overlay.')
    vw.add_argument('--no-vision-window', dest='vision_window', action='store_false', help='Disable perception overlay window.')
    parser.add_argument('--vision-mode', choices=('rhanet', 'classical'), default='rhanet')
    parser.add_argument('--vision-device', default='cuda:0')
    parser.add_argument('--detector-checkpoint', type=Path, default=DETECTOR)
    parser.add_argument('--vision-max-age', type=float, default=1.0)
    parser.add_argument('--motion-compensation', choices=('leg_imu', 'none'), default='leg_imu')
    parser.add_argument('--rear-centerline-mode', choices=('skeleton', 'cross_sections'), default='cross_sections')
    parser.add_argument('--rear-path-memory-s', type=float, default=0.6)
    parser.add_argument('--rear-occlusion-extension', type=float, default=0.05)
    parser.add_argument('--working-clearance-m', type=float, default=0.025)
    parser.add_argument(
        '--eval-bias-y-m', type=float, default=0.0,
        help='Evaluation-only unmodeled lateral tip bias in base_link (m), e.g. 0.04 to verify PI integral cancellation.',
    )
    parser.add_argument(
        '--start-hold-s', type=float, default=None,
        help='Zero-speed RL settling duration before startup ramp (default 0.35 s for VF3 track_stop, 0.0 s otherwise).',
    )
    parser.add_argument('--warmup-timeout', type=float, default=45.0)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/vf2_vision')
    parser.add_argument(
        '--lifecycle', action='store_true', default=False,
        help='Run full real-world operational lifecycle: prone -> stand -> unfold -> rear visual align -> VF2 tracking -> brake/lift -> stow -> prone.',
    )
    parser.add_argument(
        '--manual', action='store_true', default=False,
        help='Interactive foreground terminal keys (0 stand, 1 unfold+align, 2 start VF2 tracking, 9 stop+stow+lie down). Implies --lifecycle.',
    )
    args = parser.parse_args(argv)
    if args.manual:
        args.lifecycle = True
        if not args.viewer:
            parser.error('--manual requires --viewer')
        if args.duration != 0.0:
            parser.error('--manual requires --duration 0')
    if not (math.isfinite(args.duration) and (args.duration == 0.0 or args.duration >= 0.02)):
        parser.error('--duration must be 0 or >= 0.02 s')
    if not (math.isfinite(args.speed) and 0.0 < args.speed <= 0.4):
        parser.error('--speed must be in (0, 0.4]')
    if not (math.isfinite(args.curvature) and 0.0 <= args.curvature <= 1.0):
        parser.error('--curvature must be in [0.0, 1.0] 1/m')
    if not (math.isfinite(args.eval_bias_y_m) and abs(args.eval_bias_y_m) <= 0.08):
        parser.error('--eval-bias-y-m must be finite and within [-0.08, 0.08] m')
    return args


def _native_snapshot(mujoco, model, data, adapter: VE1MujocoAdapter, dofs) -> dict:
    forces = np.zeros((model.nbody, 3))
    for index in range(data.ncon):
        contact = data.contact[index]
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        world = contact.frame.reshape(3, 3).T @ force[:3]
        first, second = model.geom_bodyid[[contact.geom1, contact.geom2]]
        forces[first] -= world
        forces[second] += world
    return dict(
        body_contact_force_world_n=forces.tolist(),
        drive_effort19_nm=data.actuator_force[adapter.actuator_ids19].copy().tolist(),
        native_constraint_effort19_nm=data.qfrc_constraint[dofs].copy().tolist(),
    )


def _offline_distance_to_tape_xy_m(point_xy: np.ndarray, stations: np.ndarray) -> float:
    """Offline evaluation metric ONLY (never fed to perception, controller, or actor)."""
    y_tape = float(np.interp(float(point_xy[0]), stations[:, 0], stations[:, 1]))
    return abs(float(point_xy[1]) - y_tape)


def _cylinder_rim_z_m(tip_w: np.ndarray, axis_w: np.ndarray, length: float = 1.1, radius: float = 0.028) -> float:
    az = float(np.clip(axis_w[2], -1.0, 1.0))
    radial = radius * math.sqrt(max(0.0, 1.0 - az * az))
    return float(tip_w[2]) - (max(0.0, length * az) + radial)


def _compensated_rear_points_b(packet, motion, control_time_s: float):
    """Transport observed rear seam points from capture time to control time via leg/IMU odometry."""
    if not isinstance(packet, dict):
        return None
    rear = packet.get('rear')
    if not isinstance(rear, dict):
        return None
    pts = np.asarray(rear.get('points_b', []), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3 or not np.isfinite(pts).all():
        return None
    if motion is None:
        return pts
    capture_s = rear.get('capture_sim_time_s')
    if capture_s is None:
        return pts
    try:
        r, t = motion.relative(float(capture_s), float(control_time_s))
        return pts @ r.T + t
    except (KeyError, TypeError, ValueError):
        return pts


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ.setdefault('MUJOCO_GL', 'glfw' if args.viewer else 'egl')
    import mujoco
    import torch
    from vd1_mujoco_velocity_impulse import VelocityImpulseConstraints
    from vd12_visual_control import VD12VisualController
    from vd14_motion_compensation import (
        FootLoadSensors,
        LegKinematics,
        MotionCompensatedVisualController,
        SensorMotionHistory,
    )
    from vd14_viewer import SpectatorState
    from vd5_camera_geometry import measured_camera_calibration
    from ve1_gun_mask import VE1FramePublisher

    if args.vision_mode == 'rhanet' and not args.detector_checkpoint.is_file():
        raise FileNotFoundError('RHANet checkpoint missing (no truth fallback): ' + str(args.detector_checkpoint))
    torch.set_num_threads(1)

    ckpt_path = args.checkpoint.expanduser().resolve(strict=True)
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    agent = checked.load_yaml(ckpt_path.parent / 'params/agent.yaml')
    saved = checked.load_yaml(ckpt_path.parent / 'params/env.yaml')
    ckpt_info = validate_vf2_checkpoint(checkpoint, agent, saved)
    actor = load_vf2_actor(checkpoint)

    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(
        tempfile.mkdtemp(prefix='vf2_vision_' + time.strftime('%Y%m%d_%H%M%S') + '_', dir=args.output_root.resolve())
    )
    scene_cache = Path(tempfile.mkdtemp(prefix='vf2_scene_', dir='/dev/shm'))

    cameras = measured_camera_calibration()
    stations, road_profile = ve1_tape_profile(args.curvature, args.road_seed)
    scene_xml = build_ve1_scene(
        args.curvature,
        scene_cache,
        timestep=0.005,
        road_surface='tape',
        camera_calibration=cameras,
        odometry_sensors=(args.motion_compensation == 'leg_imu'),
        light_background=True,
        tape_stations=stations,
    )
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    audit = validate_ve1_model(model)
    shared.save(output / 'asset_audit.json', audit)

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('ve1_default').id)
    adapter = VE1MujocoAdapter(model, physx_implicit_position=True)
    default_q = VE1_DEFAULT_Q19.copy()
    qids = model.jnt_qposadr[adapter.joint_ids19]
    dofs = model.jnt_dofadr[adapter.joint_ids19]
    data.qpos[2] = 0.530
    data.qpos[qids] = default_q
    data.qvel[:] = 0.0
    adapter.apply_targets(data, default_q)
    mujoco.mj_forward(model, data)

    constraint = VelocityImpulseConstraints(model, adapter.joint_ids19, adapter.velocity_limit19)
    guard = VE1GunGeometryGuard(model)
    initial_geometry = guard.evaluate(data)

    base = model.body('base_link').id
    tcp = model.site('tool_tcp').id
    tool = model.body('ar5_link7').id
    feet = [model.body(name).id for name in VE1_FEET]
    illegal = [
        idx for idx in range(1, model.nbody)
        if VE1_ILLEGAL_BODY_RE.fullmatch(model.body(idx).name or '')
    ]
    if not illegal:
        raise ValueError('VF2 illegal-contact body registry empty')

    initial_p, initial_q = ve1_encoder_tcp_pose(default_q[VE1_ARM_INDICES])
    mj_tcp_b = data.xmat[base].reshape(3, 3).T @ (data.site_xpos[tcp] - data.xpos[base])
    np.testing.assert_allclose(mj_tcp_b, initial_p, atol=1e-6)

    eval_bias_b = np.array((0.0, float(args.eval_bias_y_m), 0.0), dtype=np.float64)
    vf2_observer = VF2ClosedLoopObserver()

    motion = motion_loads = None
    if args.motion_compensation == 'leg_imu':
        motion_loads = FootLoadSensors(model)
        motion = SensorMotionHistory(LegKinematics(VE1_URDF_PATH, VE1_ACTOR_JOINT_NAMES), partial_support=True)
        if not args.lifecycle:
            motion.sample(
                0.0,
                motion_loads.proprioception(adapter.read_proprioception(data), data),
                motion_loads.read(data),
            )

    def make_controller():
        if motion is not None:
            return MotionCompensatedVisualController(
                initial_p, initial_q, motion_history=motion,
                speed=args.speed, trailing_distance=VE1_WORK_DISTANCE_M,
                working_clearance_m=args.working_clearance_m,
                stale_timeout_s=args.vision_max_age,
                rear_path_memory_s=args.rear_path_memory_s,
                max_occlusion_extension=args.rear_occlusion_extension,
                historical_tangent_estimate=False,
            )
        return VD12VisualController(
            initial_p, initial_q,
            speed=args.speed, trailing_distance=VE1_WORK_DISTANCE_M,
            working_clearance_m=args.working_clearance_m,
            stale_timeout_s=args.vision_max_age,
            rear_path_memory_s=args.rear_path_memory_s,
            max_occlusion_extension=args.rear_occlusion_extension,
            historical_tangent_estimate=False,
        )

    def controller_update(ctrl, pkt, now, dt):
        if motion is not None:
            return ctrl.update(pkt, now, dt, control_time_s=float(data.time))
        return ctrl.update(pkt, now, dt)

    def _cam_cal(name: str) -> dict:
        c = cameras[name]
        return dict(
            position=c['position_b'],
            quaternion_wxyz=c['quaternion_ros_wxyz'],
            intrinsic_matrix=c['intrinsic_matrix'],
        )

    publisher = VE1FramePublisher(output, _cam_cal('front_rgb'), _cam_cal('rear_d435i'), None)
    renderer = mujoco.Renderer(model, height=480, width=640)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    frames = 0
    capture_sim_times: dict[int, float] = {}

    def capture():
        nonlocal frames
        stamp = time.monotonic()
        sensor = adapter.read_proprioception(data)
        renderer.disable_depth_rendering()
        update_sensor_scene(renderer, data, 'front_rgb', options)
        front = renderer.render().copy()
        update_sensor_scene(renderer, data, 'rear_d435i', options)
        rear = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        published = publisher.publish(
            front, rear, depth,
            front_frame=frames, rear_frame=frames,
            capture_timestamp=stamp, sim_time_s=float(data.time),
            rear_arm_joint_positions=sensor['q'][VE1_ARM_INDICES],
        )
        if not published:
            raise RuntimeError('Paired camera capture did not advance')
        capture_sim_times[frames] = float(data.time)
        while len(capture_sim_times) > 128:
            del capture_sim_times[next(iter(capture_sim_times))]
        frames += 1

    bridge_script = SCRIPTS_DIR / 'run_ve1_dual_camera_bridge.py'
    bridge_cmd = [
        sys.executable, '-B', str(bridge_script),
        '--exchange-dir', str(output),
        '--rhacracknet-root', str(RHANET_ROOT),
        '--mode', args.vision_mode,
        '--device', args.vision_device,
        '--checkpoint', str(args.detector_checkpoint),
        '--gun-mask-urdf', str(VE1_URDF_PATH),
        '--gun-mask-near-plane-m', str(model.vis.map.znear * model.stat.extent),
        '--rear-centerline-mode', args.rear_centerline_mode,
        '--rear-work-distance-m', str(VE1_WORK_DISTANCE_M),
        '--rear-target-occlusion-extension-m', str(args.rear_occlusion_extension),
        '--save-overlay',
        '--max-frame-age-s', str(args.vision_max_age),
    ]
    if args.vision_window:
        bridge_cmd.append('--display')

    manifest = dict(
        version='VF2',
        checkpoint=str(ckpt_path),
        checkpoint_sha256=shared.sha256(ckpt_path),
        checkpoint_info=ckpt_info,
        actor_observations=VF2_OBS_DIM,
        actor_actions=19,
        joint_order=list(VE1_ACTOR_JOINT_NAMES),
        command_source='rendered front RGB and rear aligned RGB-D -> 8D PI point-to-line in IMU frame H (NO privileged info)',
        truth_command_fallback=False,
        perception_mode=args.vision_mode,
        detector_checkpoint=str(args.detector_checkpoint),
        motion_compensation=args.motion_compensation,
        working_clearance_m=args.working_clearance_m,
        eval_bias_y_m=args.eval_bias_y_m,
        work_distance_m=VE1_WORK_DISTANCE_M,
        tcp_pos_in_link7_m=list(VE1_TCP_POS_IN_LINK7),
        rendered_road=road_profile,
        curvature_cap_per_m=args.curvature,
        speed_mps=args.speed,
        lifecycle=args.lifecycle,
        manual=args.manual,
        initial_geometry=initial_geometry,
        simulation_only=True,
    )
    shared.save(output / 'manifest.json', manifest)
    print(f'[VF2 VISION] Output dir: {output}', flush=True)

    stopped = [False]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.__setitem__(0, True))

    viewer = process = spectator = None
    life = keys = None
    packet = None
    status = {}
    pose = np.concatenate((initial_p, initial_q))
    base_command = np.zeros(3, dtype=np.float64)
    target = default_q.copy()
    support_waiting = False
    vision_log = (output / 'vision_bridge.log').open('w')
    count = actor_count = new_measurements = 0
    measured_steps = memory_steps = estimated_steps = directly_observed_steps = 0
    support_wait_steps = support_wait_events = support_wait_recoveries = 0
    was_support_waiting = False
    minimum_clr = initial_geometry['minimum_clearance_lower_bound_m']
    reason, terminal, error_text = 'not_started', None, None
    previous = np.zeros(19, dtype=np.float32)
    history, latch = deque(maxlen=20), checked.GeometryLatch()
    latch.sample(initial_geometry, 0)
    warmup_rejection = None
    started_wall = None

    # Offline evaluation accumulators (strictly read-only, never passed to control).
    eval_tape_err_mm: list[float] = []
    eval_vf2_lat_mm: list[float] = []
    eval_vf2_z_mm: list[float] = []
    eval_integral_ms: list[float] = []
    eval_rim_z_mm: list[float] = []
    eval_vx: list[float] = []
    eval_bz_mm: list[float] = []
    eval_pitch_deg: list[float] = []
    eval_roll_deg: list[float] = []
    eval_tool_fz: list[float] = []
    eval_foot_fz: list[np.ndarray] = []

    from ve1_lifecycle import LifecycleInterrupted, VE1_LEG_IDX, VE1Lifecycle

    def sample_parked_motion():
        if motion is not None:
            motion.sample(
                float(data.time),
                motion_loads.proprioception(adapter.read_proprioception(data), data),
                motion_loads.read(data),
            )

    try:
        if args.manual:
            from vd22_terminal_keys import TerminalKeys
            keys = TerminalKeys()
        if latch.violated:
            reason, terminal = 'vd12_exclusion_at_reset', latch.first
        else:
            env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            process = subprocess.Popen(
                bridge_cmd, stdin=subprocess.DEVNULL, stdout=vision_log, stderr=subprocess.STDOUT, env=env
            )
            if args.viewer:
                import mujoco.viewer
                spectator = SpectatorState(scene_xml, data)
                viewer = mujoco.viewer.launch_passive(spectator.model, spectator.data)
                with viewer.lock():
                    shared.configure_camera(viewer.cam, data.xpos[base])
                    viewer.opt.geomgroup[3] = 0

            if args.lifecycle:
                last_display = time.monotonic()

                def display_transition():
                    nonlocal last_display
                    if stopped[0] or (viewer and not viewer.is_running()):
                        raise LifecycleInterrupted('lifecycle interrupted by user or viewer closed')
                    if viewer:
                        with viewer.lock():
                            spectator.update(data)
                            viewer.cam.lookat[:] = data.xpos[base] + np.array((-0.28, 0.0, 0.05))
                        viewer.sync()
                        now_d = time.monotonic()
                        if now_d - last_display > 0.15:
                            last_display = now_d
                        sleep_s = last_display + 0.02 - now_d
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)
                        last_display = time.monotonic()

                life = VE1Lifecycle(model, data, adapter, constraint, output, display_fn=display_transition)
                life.prepare(keys=keys)
                initial_p, initial_q = ve1_encoder_tcp_pose(adapter.read_proprioception(data)['q'][VE1_ARM_INDICES])
                pose = np.concatenate((initial_p, initial_q))
                sample_parked_motion()

            deadline = time.monotonic() + args.warmup_timeout
            first_visual = None
            controller = None
            while time.monotonic() < deadline:
                if stopped[0] or (viewer and not viewer.is_running()):
                    reason = 'interrupted_before_vision_ready'
                    break
                if process.poll() is not None:
                    raise RuntimeError('VF2 vision bridge exited during warmup; see vision_bridge.log')
                capture()
                packet, rejection = visual_packet(
                    output / 'latest_dual_trajectory.json', publisher,
                    sim_time_s=float(data.time), capture_sim_times=capture_sim_times, max_age_s=args.vision_max_age,
                )
                if packet is not None and packet.get('valid') is True:
                    candidate = make_controller()
                    visual = controller_update(candidate, packet, now=time.monotonic(), dt=0.02)
                    if visual['status']['valid']:
                        controller, first_visual = candidate, visual
                        break
                    rejection = visual['status']['reason']
                warmup_rejection = rejection or (packet or {}).get('reason')
                if viewer:
                    with viewer.lock():
                        spectator.update(data)
                    viewer.sync()
                time.sleep(0.02)

            if first_visual is None and reason == 'not_started':
                reason = 'vision_warmup_timeout'
                terminal = dict(reason=warmup_rejection)

            if life is not None and first_visual is not None:
                print('[VF2 LIFECYCLE] -> rear_work_align (pure-vision parked 5-DOF IK; actor disabled)', flush=True)
                alignment_ticks = 0
                for tick in itertools.count():
                    tick_start = time.monotonic()
                    if stopped[0] or (viewer and not viewer.is_running()):
                        raise LifecycleInterrupted('interrupted during rear visual alignment')
                    if process.poll() is not None:
                        raise RuntimeError('VF2 vision bridge exited during rear alignment; see vision_bridge.log')
                    if tick % 2 == 0:
                        capture()
                    packet, rejection = visual_packet(
                        output / 'latest_dual_trajectory.json', publisher,
                        sim_time_s=float(data.time), capture_sim_times=capture_sim_times,
                        max_age_s=args.vision_max_age,
                    )
                    visual = first_visual if tick == 0 else controller_update(controller, packet, now=time.monotonic(), dt=0.02)
                    st_align = visual['status']
                    display_tmp = output / '.latest_control_status.tmp.json'
                    shared.save(
                        display_tmp,
                        dict(
                            control_state='rear_work_align',
                            valid=st_align['valid'],
                            reason=st_align['reason'],
                            control_update_monotonic_s=time.monotonic(),
                        ),
                    )
                    display_tmp.replace(output / 'latest_control_status.json')
                    align_support_wait = rear_support_wait_can_step(
                        visual, version=22, motion_compensation=args.motion_compensation
                    )
                    if not st_align['valid'] and not align_support_wait:
                        raise RuntimeError(
                            'Rear work alignment lost visual support: ' + str(rejection or st_align['reason'])
                        )
                    if align_support_wait:
                        life.step_50hz(life.target, policy_legs=False, arm_grav_weight=0.0, after_step=sample_parked_motion)
                        alignment_ticks += 1
                        if alignment_ticks >= 1200:
                            raise RuntimeError('Rear work point not reached within 24 sim seconds; actor inhibited')
                        sleep_a = 0.02 - (time.monotonic() - tick_start)
                        if sleep_a > 0.0:
                            time.sleep(sleep_a)
                        continue
                    stamps = st_align.get('rear_target_source_sequences', ())
                    age_limit = args.rear_path_memory_s if st_align.get('rear_memory_used') else args.vision_max_age
                    if any(
                        s not in capture_sim_times or not (-1e-9 <= float(data.time) - capture_sim_times[s] <= age_limit + 1e-9)
                        for s in stamps
                    ):
                        raise RuntimeError('Rear alignment visual source expired')
                    local_pose = (*motion.pose_at(float(data.time)), True) if motion is not None else (np.eye(3), np.zeros(3), False)
                    if life.align_tick(visual, sample_parked_motion, local_pose):
                        alignment_ticks = 0
                        if keys is not None:
                            keys.arm('2', '枪尖已对准后方视觉焊缝工作位：按 2 开始 VF2 闭环纯视觉行走追踪（无需回车）。')
                        if keys is None or keys.take('2'):
                            first_visual = visual
                            break
                        life.step_50hz(life.target, policy_legs=False, arm_grav_weight=0.0, after_step=sample_parked_motion)
                    else:
                        if keys is not None:
                            keys.arm(None)
                        alignment_ticks += 1
                        if alignment_ticks % 50 == 0:
                            ra = life.stats.get('rear_alignment', {})
                            print(
                                f"[VF2 ALIGN] t={float(data.time):.2f}s err={ra.get('error_m', 0)*1000:.1f}mm "
                                f"axis={math.degrees(ra.get('axis_error_rad', 0)):.1f}deg "
                                f"blend={st_align.get('startup_blend', 0):.2f} locked={ra.get('consecutive_frames', 0)}/5",
                                flush=True,
                            )
                        if alignment_ticks >= 1200:
                            raise RuntimeError('Rear work point not reached within 24 sim seconds; actor inhibited')
                    sleep_a = 0.02 - (time.monotonic() - tick_start)
                    if sleep_a > 0.0:
                        time.sleep(sleep_a)

            if first_visual is not None:
                reason = 'duration_complete'
                if life is not None:
                    from vd5_mujoco_control import startup_fraction
                    handoff_wall = time.monotonic()

                    def handoff_tick(i):
                        nonlocal first_visual, packet, handoff_wall
                        if i % 2 == 0:
                            capture()
                        pkt, _ = visual_packet(
                            output / 'latest_dual_trajectory.json', publisher,
                            sim_time_s=float(data.time), capture_sim_times=capture_sim_times,
                            max_age_s=args.vision_max_age,
                        )
                        if pkt is not None:
                            packet = pkt
                            vis_h = controller_update(controller, packet, now=time.monotonic(), dt=0.02)
                            if vis_h['status']['valid']:
                                first_visual = vis_h
                        if not viewer:
                            delay_h = 0.02 - (time.monotonic() - handoff_wall)
                            if delay_h > 0.0:
                                time.sleep(delay_h)
                            handoff_wall = time.monotonic()

                    life.prepare_policy_handoff(
                        duration_s=0.40,
                        after_step=sample_parked_motion,
                        on_tick=handoff_tick,
                    )
                    life.begin_tracking()

                vf2_observer.reset()
                started_wall = time.monotonic()
                series_tag = ckpt_info.get('series', 'VF2')
                start_hold_s = (
                    float(args.start_hold_s)
                    if args.start_hold_s is not None
                    else (0.35 if ckpt_info.get('stage_key') == 'track_stop' else 0.0)
                )
                print(
                    f'[{series_tag} VISION] First measured front/rear pair accepted (mode={args.vision_mode}, '
                    f'clearance={args.working_clearance_m*1000:.1f}mm, eval_bias_y={args.eval_bias_y_m*1000:+.1f}mm, '
                    f'start_hold={start_hold_s:.2f}s); starting 74-to-19 {series_tag} PI closed-loop actor.',
                    flush=True,
                )
                with gzip.open(output / 'actor_50hz.jsonl.gz', 'wt') as actor_log:
                    for step in control_steps(args.duration):
                        tick_wall = time.monotonic()
                        if keys is not None and step > 0:
                            keys.arm('9', f'{series_tag} 闭环行走追踪中：按 9 停止、抬枪制动、收臂并趴下（无需回车）。')
                            if keys.take('9'):
                                reason = 'manual_down'
                                break
                        if stopped[0] or (viewer and not viewer.is_running()):
                            reason = 'interrupted_or_viewer_closed'
                            break
                        if process.poll() is not None:
                            reason = 'vision_bridge_exit'
                            break
                        if step == 0:
                            visual = first_visual
                        else:
                            if step % 2 == 0:
                                capture()
                            packet, rejection = visual_packet(
                                output / 'latest_dual_trajectory.json', publisher,
                                sim_time_s=float(data.time), capture_sim_times=capture_sim_times,
                                max_age_s=args.vision_max_age,
                            )
                            visual = controller_update(controller, packet, now=time.monotonic(), dt=0.02)

                        status = visual['status']
                        support_waiting = rear_support_wait_can_step(
                            visual, version=22, motion_compensation=args.motion_compensation
                        )
                        display_tmp = output / '.latest_control_status.tmp.json'
                        shared.save(
                            display_tmp,
                            dict(
                                control_state=status['control_state'],
                                valid=status['valid'],
                                reason=status['reason'],
                                control_update_monotonic_s=time.monotonic(),
                            ),
                        )
                        display_tmp.replace(output / 'latest_control_status.json')

                        if not status['valid'] and not support_waiting:
                            reason = 'vision_invalid'
                            terminal = dict(sim_time_s=count * 0.005, visual_status=status, packet_rejection=rejection)
                            shared.save(output / 'visual_terminal.json', terminal)
                            break

                        status.update(capture_clock_ages(packet, float(data.time), capture_sim_times, args.vision_max_age))
                        sensor = adapter.read_proprioception(data)
                        pose = np.asarray(visual['tool_pose_b'], dtype=np.float64)
                        base_command = np.asarray(visual['base_command_b'], dtype=np.float64)
                        if life is not None:
                            from vd5_mujoco_control import startup_fraction
                            base_command = base_command * startup_fraction(max(0.0, step * 0.02 - start_hold_s))

                        tcp_b, _ = ve1_encoder_tcp_pose(sensor['q'][VE1_ARM_INDICES])
                        rear_pts_b = _compensated_rear_points_b(packet, motion, float(data.time))
                        line_obs_8d, line_diag = vf2_observer.update(
                            pose[:3],
                            tcp_b,
                            sensor['gravity_b'],
                            dt_s=0.02,
                            rear_points_b=rear_pts_b,
                            freeze_integral=bool(support_waiting),
                            eval_bias_b=eval_bias_b,
                        )
                        obs = build_vf2_actor_observation(base_command, line_obs_8d, sensor, default_q, previous)
                        with torch.inference_mode():
                            action = actor(torch.from_numpy(obs).unsqueeze(0)).numpy()[0]
                        if action.shape != (19,) or not np.isfinite(action).all():
                            raise ValueError('Invalid VF2 actor action')
                        raw_target = ve1_processed_joint_target(default_q, action)
                        if life is not None:
                            target, policy_legs_ready = life.blend_tracking_target(raw_target)
                        else:
                            target, policy_legs_ready = raw_target, True

                        actor_log.write(
                            json.dumps(
                                dict(
                                    time_s=step * 0.02,
                                    sim_time_s=float(data.time),
                                    base_command_b=base_command.tolist(),
                                    vf2_line_obs_8d=line_obs_8d.tolist(),
                                    vf2_signed_lat_err_m=line_diag['signed_lat_err_m'],
                                    vf2_ez_h_m=line_diag['ez_h_m'],
                                    vf2_integral_norm_ms=line_diag['integral_norm_ms'],
                                    vf2_t_xy_h=line_diag['t_xy_h'],
                                    vf2_tangent_valid=line_diag['tangent_valid'],
                                    visual_valid=bool(status['valid']),
                                    support_waiting=bool(support_waiting),
                                    source_sequence=status.get('source_sequence'),
                                    action=action.tolist(),
                                    joint_target19_rad=target.tolist(),
                                ),
                                allow_nan=False,
                            ) + '\n'
                        )
                        previous = action.copy()
                        actor_count += 1
                        support_wait_steps += int(support_waiting)
                        support_wait_events += int(support_waiting and not was_support_waiting)
                        support_wait_recoveries += int(status.get('resumed_from_rear_support_wait', False))
                        if support_waiting != was_support_waiting:
                            print(
                                '[VF2 VISION] Rear work point: '
                                + ('WAIT (zero-travel hold)' if support_waiting else 'SUPPORTED (resumed)'),
                                flush=True,
                            )
                        was_support_waiting = support_waiting
                        new_measurements += int(status['measurement_is_new'])
                        measured_steps += int(status['measurement_valid'])
                        memory_steps += int(status.get('rear_memory_used', False))
                        estimated_steps += int(status.get('target_estimated', False))
                        directly_observed_steps += int(status.get('rear_target_directly_observed', False))

                        for _ in range(4):
                            adapter.apply_targets(data, target)
                            if life is not None and not policy_legs_ready:
                                s_sub = adapter.read_proprioception(data)
                                legs = VE1_LEG_IDX
                                data.ctrl[adapter.actuator_ids19[legs]] = np.clip(
                                    life.kp[legs] * (target[legs] - s_sub['q'][legs]) - life.kd[legs] * s_sub['qd'][legs],
                                    -adapter.effort_limit19[legs],
                                    adapter.effort_limit19[legs],
                                )
                            native = {}

                            def observe_native(current):
                                native.update(_native_snapshot(mujoco, model, current, adapter, dofs))

                            constraint.step(data, evaluation_observer=observe_native)
                            count += 1
                            if life is not None:
                                life.sample('tracking')
                            if motion is not None:
                                m_in = motion_loads.proprioception(adapter.read_proprioception(data), data)
                                motion.sample(float(data.time), m_in, motion_loads.read(data))

                            geometry = guard.evaluate(data)
                            reject = latch.sample(geometry, count)
                            minimum_clr = min(minimum_clr, geometry['minimum_clearance_lower_bound_m'])
                            rot = data.xmat[base].reshape(3, 3)
                            tilt = math.acos(float(np.clip(rot[2, 2], -1.0, 1.0)))
                            forces = np.asarray(native['body_contact_force_world_n'])
                            tool_fz = max(float(forces[tool, 2]), 0.0)
                            history.append(tool_fz)
                            causes = shared.termination_causes(forces, history, illegal, tilt)
                            causes['vd12_gun_exclusion'] = reject

                            if count * 0.005 >= 3.0:
                                eval_bz_mm.append(float(data.xpos[base, 2]) * 1000.0)
                                sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
                                eval_roll_deg.append(math.degrees(math.atan2(rot[2, 1], rot[2, 2])))
                                eval_pitch_deg.append(math.degrees(math.atan2(-rot[2, 0], sy)))
                                eval_tool_fz.append(tool_fz)
                                eval_foot_fz.append(forces[feet, 2].copy())

                        if count * 0.005 >= 3.0:
                            rot = data.xmat[base].reshape(3, 3)
                            vx_b = float((rot.T @ data.qvel[:3])[0])
                            tcp_w = data.site_xpos[tcp].copy()
                            tcp_eff_w = tcp_w + rot @ eval_bias_b
                            axis_w = data.site_xmat[tcp].reshape(3, 3)[:, 0]
                            eval_vx.append(vx_b)
                            eval_tape_err_mm.append(_offline_distance_to_tape_xy_m(tcp_eff_w[:2], stations) * 1000.0)
                            eval_vf2_lat_mm.append(abs(float(line_diag['signed_lat_err_m'])) * 1000.0)
                            eval_vf2_z_mm.append(abs(float(line_diag['ez_h_m'])) * 1000.0)
                            eval_integral_ms.append(float(line_diag['integral_norm_ms']))
                            eval_rim_z_mm.append(_cylinder_rim_z_m(tcp_w, axis_w) * 1000.0)

                        if any(causes.values()):
                            reason = '+'.join(k for k, v in causes.items() if v)
                            terminal = dict(physics_step=count, time_s=count * 0.005, causes=causes, first_geometry=latch.first)
                            break

                        if step % 50 == 0:
                            actor_log.flush()
                            rot = data.xmat[base].reshape(3, 3)
                            vx_now = float((rot.T @ data.qvel[:3])[0])
                            tcp_now = data.site_xpos[tcp]
                            tcp_eff_now = tcp_now + rot @ eval_bias_b
                            axis_now = data.site_xmat[tcp].reshape(3, 3)[:, 0]
                            tape_err = _offline_distance_to_tape_xy_m(tcp_eff_now[:2], stations) * 1000.0
                            rim_now = _cylinder_rim_z_m(tcp_now, axis_now) * 1000.0
                            print(
                                f"[VF2 VISION] t={count*0.005:5.2f}s (sim={float(data.time):5.2f}s) seq={status['source_sequence']} "
                                f"age={status['capture_age_s']:.3f}s vx={vx_now:.3f} "
                                f"tape_y={tape_err:.1f}mm lat_h={line_diag['signed_lat_err_m']*1000:+.1f}mm "
                                f"ez_h={line_diag['ez_h_m']*1000:+.1f}mm |I|={line_diag['integral_norm_ms']*1000:.1f}mm·s "
                                f"rim_z={rim_now:.1f}mm clr={minimum_clr*1000:.1f}mm",
                                flush=True,
                            )
                            overlay = output / 'latest_dual_overlay.png'
                            if overlay.is_file():
                                shutil.copyfile(overlay, output / f'overlay_{count*0.005:.2f}s.png')

                        if viewer:
                            with viewer.lock():
                                spectator.update(data)
                                viewer.cam.lookat[:] = data.xpos[base] + np.array((-0.28, 0.0, 0.05))
                            viewer.sync()

                        delay = 0.02 - (time.monotonic() - tick_wall)
                        if delay > 0.0:
                            time.sleep(delay)

                if life is not None and actor_count > 0 and (
                    reason in ('duration_complete', 'manual_down', 'vision_invalid')
                    or (
                        keys is None
                        and reason == 'interrupted_or_viewer_closed'
                        and stopped[0]
                        and (not viewer or viewer.is_running())
                    )
                ):
                    if reason == 'vision_invalid':
                        print(
                            '[VF2 LIFECYCLE] Vision invalid during tracking -> executing fail-safe '
                            'braking, rod lift, arm stow, and prone recovery.',
                            flush=True,
                        )
                    stopped[0] = False

                    use_rl_arm_brake = (series_tag == 'VF3')

                    def brake_actor(cmd_b, lift_z_m=0.0):
                        nonlocal previous
                        s_now = adapter.read_proprioception(data)
                        tcp_now_b, _ = ve1_encoder_tcp_pose(s_now['q'][VE1_ARM_INDICES])
                        brake_target_b = pose[:3].copy()
                        if lift_z_m > 0.0:
                            g_vec = np.asarray(s_now['gravity_b'], dtype=np.float64)
                            g_norm = float(np.linalg.norm(g_vec))
                            if g_norm > 1e-6:
                                brake_target_b = brake_target_b + float(lift_z_m) * (-g_vec / g_norm)
                        l_obs, _ = vf2_observer.update(
                            brake_target_b,
                            tcp_now_b,
                            s_now['gravity_b'],
                            dt_s=0.02,
                            rear_points_b=None,
                            freeze_integral=True,
                            eval_bias_b=eval_bias_b,
                        )
                        ob = build_vf2_actor_observation(cmd_b, l_obs, s_now, default_q, previous)
                        with torch.inference_mode():
                            previous = actor(torch.from_numpy(ob).unsqueeze(0)).numpy()[0]
                        return ve1_processed_joint_target(default_q, previous)

                    brake_plane = None
                    if motion is not None and packet is not None and status.get('valid') and not support_waiting:
                        from vd22_lifecycle import transported_brake_plane
                        brake_plane = transported_brake_plane(
                            motion, packet['rear'], lambda: float(data.time), time.monotonic, args.vision_max_age
                        )
                    life.stop_and_lie_down(
                        target,
                        base_command,
                        brake_actor,
                        brake_plane_fn=brake_plane,
                        sample_motion_fn=(sample_parked_motion if brake_plane is not None else None),
                        rl_arm_brake=use_rl_arm_brake,
                    )
    except LifecycleInterrupted:
        reason = 'interrupted_or_viewer_closed'
    except Exception as exc:
        reason, error_text = 'runtime_error', repr(exc)
        print(error_text, file=sys.stderr, flush=True)
    finally:
        if keys is not None:
            keys.close()
        if life is not None:
            life.save()
        active_end = time.monotonic()
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        vision_log.close()
        if viewer:
            viewer.close()
        renderer.close()
        shutil.rmtree(scene_cache, ignore_errors=True)

        offline_eval = {}
        if eval_tape_err_mm:
            bz = np.asarray(eval_bz_mm)
            pr = np.asarray(eval_pitch_deg)
            rr = np.asarray(eval_roll_deg)
            ffz = np.asarray(eval_foot_fz)
            contact = ffz > 15.0
            all4 = float(contact.all(axis=1).mean())
            offline_eval = dict(
                steady_samples_50hz=len(eval_tape_err_mm),
                mean_vx_mps=float(np.mean(eval_vx)),
                base_z_p2p_mm=float(bz.max() - bz.min()),
                pitch_p2p_deg=float(pr.max() - pr.min()),
                roll_p2p_deg=float(rr.max() - rr.min()),
                all4_stance_fraction=all4,
                vf2_lat_err_p50_mm=float(np.median(eval_vf2_lat_mm)),
                vf2_lat_err_p95_mm=float(np.percentile(eval_vf2_lat_mm, 95)),
                vf2_z_err_p50_mm=float(np.median(eval_vf2_z_mm)),
                vf2_z_err_p95_mm=float(np.percentile(eval_vf2_z_mm, 95)),
                vf2_integral_norm_mean_ms=float(np.mean(eval_integral_ms)),
                tcp_to_tape_seam_y_p50_mm=float(np.median(eval_tape_err_mm)),
                tcp_to_tape_seam_y_p95_mm=float(np.percentile(eval_tape_err_mm, 95)),
                rim_z_mean_mm=float(np.mean(eval_rim_z_mm)),
                rim_z_min_mm=float(np.min(eval_rim_z_mm)),
                tool_fz_peak_n=float(np.max(eval_tool_fz)),
                tool_contact_pct=float(np.mean(np.asarray(eval_tool_fz) > 1.0) * 100.0),
            )

        completed = reason in ('duration_complete', 'manual_down')
        user_stopped = reason in ('interrupted_before_vision_ready', 'interrupted_or_viewer_closed')
        summary = dict(
            status=('completed_vision_sample' if completed else 'stopped_by_user' if user_stopped else 'rejected'),
            reason=reason,
            runtime_error=error_text,
            lifecycle=args.lifecycle,
            manual=args.manual,
            duration_s=count * 0.005,
            total_sim_time_s=float(data.time),
            requested_duration_s=args.duration,
            physics_steps=count,
            actor_steps=actor_count,
            camera_pairs_published=frames,
            distinct_accepted_camera_pairs=new_measurements,
            measured_current_path_actor_steps=measured_steps,
            historical_path_actor_steps=memory_steps,
            estimated_target_actor_steps=estimated_steps,
            directly_observed_target_actor_steps=directly_observed_steps,
            rear_support_wait_actor_steps=support_wait_steps,
            rear_support_wait_events=support_wait_events,
            rear_support_wait_recoveries=support_wait_recoveries,
            minimum_clearance_lower_bound_m=float(minimum_clr),
            active_wall_s=None if started_wall is None else active_end - started_wall,
            truth_command_fallback=False,
            perception_mode=args.vision_mode,
            curvature_cap_per_m=args.curvature,
            road_seed=args.road_seed,
            working_clearance_m=args.working_clearance_m,
            eval_bias_y_m=args.eval_bias_y_m,
            warmup_last_rejection=warmup_rejection,
            terminal_event=terminal,
            offline_eval=offline_eval,
            lifecycle_phases=(list(life.stats.keys()) if life is not None else None),
        )
        shared.save(output / 'summary.json', summary)
        print(json.dumps(dict(output=str(output), **summary), indent=2), flush=True)

    if user_stopped:
        return 0
    return 0 if completed else 2


if __name__ == '__main__':
    raise SystemExit(main())

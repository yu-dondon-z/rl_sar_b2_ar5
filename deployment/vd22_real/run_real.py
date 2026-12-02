#!/usr/bin/env python3
"""VD22 foreground hardware runner. --check opens no robot or camera transport."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from pathlib import Path
import argparse
from collections import deque
import ctypes as ct
import fcntl
import hashlib
import json
import multiprocessing as mp
import queue
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'python'), str(ROOT/'python/vision'), str(ROOT/'python/vision/rhacracknet')]
import numpy as np
import torch
from board import Pipeline
from control import ARM, Remote, JOINTS
from dual_camera_perception import quaternion_wxyz_to_matrix
from feedback import Z1MotorResponse
from live_control import LiveControl, VISION_MAX_CAPTURE_AGE_S
from vision_timing import control_diagnostics
from live_geometry import MountedClearance, AboveBaseClearance, ReferenceUnfoldGuard
from live_input import Keys
from live_vision import worker, latest
from native_io import library, State, Command, check, send


def verify_bundle():
    for name, expected in json.loads((ROOT/'sha256.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('bundle checksum mismatch: '+name)


def bounds(names):
    root = ET.parse(ROOT/'model/robot.urdf')
    return np.array([[float(root.find(f"./joint[@name='{name}']/limit").get(k))
                      for k in ('lower','upper')] for name in names])


class ExitSignals:
    """Only explicit SIGINT authorizes release; disconnect/TERM still stop."""
    def __init__(self):
        self.exit = threading.Event()
        self.stop = threading.Event()

    def handle(self, signum, _frame=None):
        (self.exit if signum == signal.SIGINT else self.stop).set()


class FeedbackPump:
    """Read one native owner at 200 Hz; vision gets copies, never another SDK."""
    def __init__(self, lib, pipe, output, foot_order, scale, *, allow_motion=True):
        self.lib, self.pipe, self.output = lib, pipe, output
        self.order, self.scale = foot_order, scale
        self.allow_motion = allow_motion
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.enable_motion = threading.Event()
        self.row = None
        self.error = None
        self.motion_error = None
        self.initialized = False
        self.thread = threading.Thread(target=self.run, daemon=True)

    def force_fields(self, state):
        raw = np.asarray(state.foot_force)
        result = dict(foot_counts_sdk_order=raw.copy())
        if self.allow_motion:
            result['foot_load_n'] = raw[self.order]*self.scale
        return result

    def run(self):
        response = Z1MotorResponse()
        previous = None
        quiet_since = None
        deadline = time.monotonic()
        try:
            while not self.stop.is_set():
                state, acc = State(), (ct.c_double*3)()
                check(self.lib, self.lib.vd22_sensor_snapshot(ct.byref(state),acc))
                now = time.monotonic()
                if state.b2_time and state.z1_time and state.b2_time != previous:
                    previous = state.b2_time
                    q, qd = np.array(state.q), np.array(state.dq)
                    quat, gyro = np.array(state.quaternion), np.array(state.omega)
                    if not np.isfinite(np.r_[q,qd,quat,gyro,acc]).all() or abs(np.linalg.norm(quat)-1) > .02:
                        raise ValueError('invalid native proprioception')
                    diag = response.observe(state,now)
                    leg_fault = bool(state.fault in (1, 2, 5, 6) or any(state.motor_fault) or state.motor_health_latched)
                    arm_fault = bool(state.fault in (3, 4, 7) or any(state.z1_connected)
                                     or any(v & 63 for v in state.z1_error))
                    fault = leg_fault or arm_fault
                    sensor = dict(q=q,qd=qd,gyro_b=gyro,gravity_b=-quaternion_wxyz_to_matrix(quat)[2],
                                  accelerometer_b_m_s2=np.array(acc),
                                  tau=np.array(state.tau),
                                  z1_error=np.array(state.z1_error,dtype=int),
                                  z1_temperature=np.array(state.z1_temperature,dtype=int),
                                  z1_connected=np.array(state.z1_connected,dtype=int),
                                  b2_motor_fault=np.array(state.motor_fault,dtype=np.uint32),
                                  b2_motor_lost=np.array(state.motor_lost,dtype=np.uint32),
                                  motor_health_ready=bool(state.motor_health_ready),
                                  sdk_wire=dict(requests=int(state.z1_joint_requests),
                                      request_time=state.z1_joint_request_time,
                                      sent_state=int(state.z1_wire_state),track=int(state.z1_wire_track),
                                      sends=int(state.z1_sends),replies=int(state.z1_replies),
                                      suppressed=int(state.z1_suppressed)),
                                  motor_health_latched=bool(state.motor_health_latched),
                                  b2_flags=int(state.b2_flags),
                                  motor_frequency=np.array(state.motor_frequency,dtype=np.uint32),
                                  lost_baseline=np.array(state.lost_baseline,dtype=np.uint32),
                                  **self.force_fields(state),
                                  z1_receipt=state.z1_time,b2_receipt=state.b2_time,
                                  fault=fault,leg_fault=leg_fault,arm_fault=arm_fault,
                                  repeated_moving_feedback=diag['z1_motor_vector_repeated_while_moving'],
                                  keys=int(state.keys),native_fault=int(state.fault),
                                  z1_mode=int(state.z1_mode[0]))
                    if not 0 <= now-state.b2_time < .1 or not 0 <= now-state.z1_time < .1:
                        sensor['fault'] = True
                    with self.lock:
                        self.row = sensor
                        if self.allow_motion and self.enable_motion.is_set() and self.motion_error is None:
                            quiet = (max(abs(qd)) < .12 and np.linalg.norm(gyro) < .1
                                     and np.count_nonzero(sensor['foot_load_n'] > 20) >= 2
                                     and np.linalg.norm(sensor['accelerometer_b_m_s2']+9.81*sensor['gravity_b']) < 1.)
                            if not self.initialized:
                                quiet_since = (state.b2_time if quiet_since is None else quiet_since) if quiet else None
                                self.initialized = quiet_since is not None and state.b2_time-quiet_since >= .5
                            if self.initialized:
                                try:
                                    self.pipe.motion.sample(state.b2_time,sensor,sensor['foot_load_n'])
                                except Exception as exc:
                                    self.motion_error = repr(exc)
                    if self.output is not None:
                        latest(self.output,{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sensor.items()})
                deadline += .005
                self.stop.wait(max(0.,deadline-time.monotonic()))
                if time.monotonic()-deadline > .01:
                    deadline = time.monotonic()  # Gap is still checked by motion.sample.
        except Exception as exc:
            self.error = repr(exc)


def visual_reference(pipe, pump, packet, sensor, now):
    if packet is None or pump.motion_error:
        return None
    if not packet.get('valid'):
        if pipe.controller is None or pump.allow_motion:
            return None
        if not (packet.get('front', {}).get('valid') or packet.get('rear', {}).get('valid')):
            return None
    if pump.allow_motion and not pump.initialized:
        return None
    captures = [packet[name]['capture_timestamp'] for name in ('front','rear')]
    if not all(0 <= now-t <= VISION_MAX_CAPTURE_AGE_S for t in captures):
        return None
    with pump.lock:
        result = pipe.visual_tick(packet,sensor,sensor['b2_receipt'],now,use_motion=pump.allow_motion)
    status = result['status']
    return dict(valid=bool(status['valid']),
                measurement_valid=bool(status.get('measurement_valid', True)),
                directly_observed=bool(status.get('rear_target_directly_observed')),
                capture_time=min(captures), capture_age_s=now-min(captures), sequence=packet['rear']['sequence'],
                tool_pose_b=result['tool_pose_b'], base_command_b=result['base_command_b'],
                ground_plane_b=status['ground_plane_b'],
                startup_blend=status.get('startup_blend', 0.), source_status=status)


def run(pipe, args, topology):
    if socket.gethostname().split('.')[0] != topology['runtime_host']:
        raise ValueError('run requires the configured B2 PC4 host')
    if args.interface not in dict(socket.if_nameindex()).values() or args.interface == 'lo':
        raise ValueError('invalid B2 network interface')
    # Check exclusive SDK ports without constructing a control client.
    for port in (topology['z1_sdk_client_port'],):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.bind(('127.0.0.1',port))
    lockfile = (ROOT/'motion.lock').open('a')
    fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lib = library()
    lib.vd22_sensor_snapshot.argtypes = [ct.POINTER(State),ct.POINTER(ct.c_double)]
    lib.vd22_acquire_checked.restype = ct.c_int
    lib.vd22_current_command.argtypes = [ct.POINTER(Command)]
    lib.vd22_enable_manual_arm.argtypes = [ct.POINTER(Command)]
    lib.vd22_select_reference_unfold.restype=ct.c_int
    lib.vd22_reference_unfold_ready.restype=ct.c_int
    if args.sdk_prepare:
        lib.vd22_select_arm_jointctrl.restype = ct.c_int
        lib.vd22_arm_jointctrl_ready.restype = ct.c_int
    guard_class = (ReferenceUnfoldGuard if args.reference_unfold else
                   AboveBaseClearance if args.prepare_only else MountedClearance)
    guard = guard_class(ROOT/'model/robot.urdf',pipe.cfg['joint_names'])
    if args.reference_unfold:
        from arm_preparation import ReferencePreparation
        pipe.preparation=ReferencePreparation(pipe.preparation.tool)
    engine = LiveControl(pipe,bounds(pipe.cfg['joint_names']),guard,
                         prepare_only=args.prepare_only,stand_only=args.sdk_stand_only,
                         arm_cycle=args.sdk_arm_cycle)
    out = Path(tempfile.mkdtemp(prefix='live_',dir=ROOT))
    context = mp.get_context('spawn')
    incoming, outgoing, stop = context.Queue(256), context.Queue(2), context.Event()
    camera = context.Process(target=worker,args=(str(ROOT),args.device,args.interface,incoming,outgoing,stop,args.display,str(out)))
    camera_disabled = bool(args.sdk_stand_only or args.manual_arm or (args.sdk_arm_cycle and args.prepare_only))
    use_motion = bool(not args.prepare_only and args.foot_order is not None and args.newtons_per_count is not None)
    pump = FeedbackPump(lib,pipe,None if camera_disabled else incoming,
                        args.foot_order,args.newtons_per_count,allow_motion=use_motion)
    signals = ExitSignals()
    requested_stop = signals.stop
    old_handlers = {sig:signal.signal(sig,signals.handle) for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP)}
    opened = False
    controller_process = None
    controller_log = None
    last_command = None
    packet = None
    vision_message = None
    vision_completed = None
    vision_issue = 'waiting for cameras'
    release_until = 0.
    terminal_lost = False
    release_confirmed = False
    sdk_wait_started = None
    sdk_settle = None
    manual_arm_enabled = False
    first_acquired_failure = None
    remote = Remote()
    keys = Keys()
    try:
        existing = subprocess.run(['pgrep','-x','z1_ctrl'],capture_output=True).returncode == 0
        if args.sdk_prepare:
            if existing:
                raise ValueError('SDK preparation refuses an existing controller with unverified load config')
            from prepare_sdk_controller import prepare
            args.controller_dir = prepare(args.controller_dir.parent, out)
        def controller_bound():
            return any(int(line.split()[1].split(':')[1],16)==topology['z1_sdk_controller_port']
                       for line in Path('/proc/net/udp').read_text().splitlines()[1:])
        if not existing:
            if controller_bound():raise ValueError('Z1 SDK server port occupied by another process')
            controller_log = (out/'z1_controller.log').open('w')
            controller_process = subprocess.Popen(['./z1_ctrl'],cwd=args.controller_dir,
                stdin=subprocess.DEVNULL,stdout=controller_log,stderr=subprocess.STDOUT,start_new_session=True)
        limit = time.monotonic()+5
        while not controller_bound():
            if existing:
                raise ValueError('existing z1_ctrl is not serving SDK port; preserve it and exit')
            if controller_process.poll() is not None or time.monotonic()>limit:
                raise ValueError('z1_ctrl did not establish SDK server port')
            time.sleep(.02)
        if not camera_disabled:
            camera.start()
        # This is the one and only Z1 SDK connection, initially PASSIVE.
        check(lib,lib.vd2_open(args.interface.encode(),topology['z1_sdk_controller_host'].encode(),
                              topology['z1_sdk_controller_port'],topology['z1_sdk_client_port']))
        opened = True
        pump.thread.start()
        print(('人工摆臂：0仅B2起立，Z1保持PASSIVE；承托摆位后1接管当前位置；9仅保持；2禁用。'
               if args.manual_arm else
               '展收臂验证：0/A起立；1/Y展开到工作悬停位；到位后9/B收臂再趴下；运动中9/X仅停止保持；2禁用。无相机。'
               if args.sdk_arm_cycle and args.prepare_only else
               '起趴验证：0/A起立；1/2禁用；站稳后9/B平滑趴下。相机未启用。'
               if args.sdk_stand_only else
               '准备模式：0/A起立；1/Y抬高送枪并保持；2禁用；9/X停止保持。不会降低到工作面。'
               if args.prepare_only else
               '完整视觉行走模式：键盘 0/1/2/9 对应遥控器 A(起立) / Y(5秒展开并等待视觉) / R1+Y(开始视觉行走) / X(制动停止) / B(静止后5秒收臂趴下) / L1+X(急停)。'),flush=True)
        print('Ctrl+C：任何状态释放控制并退出，不等待趴下；可能失去支撑力，请先做好现场保护。双P退出仍可用。',flush=True)
        print('日志：'+str(out),flush=True)
        if args.reference_unfold:
            print('V12半增益LOWCMD单段5秒流程：5秒渐入；按1约5秒直达悬停工作位[0,2.00,-1.50,0.28,0,0]（离地~30-40mm不触地）；到位后按9约5秒直接抬离收回并趴下。',flush=True)
        deadline, notice, startup = time.monotonic(), 0., time.monotonic()
        with (out/'control.jsonl').open('w') as log:
            while True:
                if signals.exit.is_set():
                    release_confirmed = True
                    print('收到Ctrl+C：释放控制并退出，不再等待双P。',flush=True)
                    break
                now = time.monotonic()
                try:
                    key = None if terminal_lost else keys.poll()
                except (EOFError,OSError):
                    terminal_lost = True; key = '9'
                request_down = key == '9' and not terminal_lost
                if requested_stop.is_set():
                    key = '9'; requested_stop.clear()
                    request_down = False
                if key == 'P':
                    if now <= release_until and (not engine.acquired or engine.mode in ('held','stopped','prone_hold')):
                        release_confirmed = True
                        break
                    if not engine.acquired or engine.mode in ('held','stopped','prone_hold'):
                        release_until = now+3
                        print('确认机械支撑已承托负载后，再按 P：将释放位置保持。',flush=True)
                try:
                    while True:
                        msg = outgoing.get_nowait()
                        if msg['kind'] in ('packet','invalid','fatal'):
                            vision_message = msg
                        if msg['kind'] == 'packet':
                            packet = msg['packet']
                            vision_completed = msg.get('completed')
                            vision_issue = '' if packet['valid'] else str({name:packet[name].get('reason') for name in ('front','rear')})
                        elif msg['kind'] in ('invalid','fatal'):
                            packet = None
                            vision_issue = msg['reason']
                except queue.Empty:
                    pass
                if camera_disabled:
                    packet = None
                    vision_message = None
                    vision_issue = 'disabled_in_stand_only'
                elif not camera.is_alive():
                    packet = None
                    vision_message = None
                    vision_issue = 'camera process exited'
                with pump.lock:
                    sensor = pump.row
                now = time.monotonic()
                if sensor is None:
                    if pump.error or now-startup > 8:raise RuntimeError(pump.error or 'no B2/Z1 feedback')
                    if key == '9':break
                    time.sleep(.005);continue
                event = remote.event(sensor['keys'])
                remote_key = {'stand':'0','prepare':'1','track':'2','stop':'9','down':'9','emergency':'9'}.get(event)
                if remote_key == '9':
                    request_down = event == 'down' and key != '9'
                key = '9' if key == '9' or remote_key == '9' else key or remote_key
                visual = None
                sdk_ready_native = None
                sdk_ready_feedback = None
                sdk_just_acquired = False
                try:
                    if pump.error or sensor['fault'] or sensor['repeated_moving_feedback']:
                        raise ValueError(pump.error or 'native actuator feedback fault')
                    if now-sensor['b2_receipt'] >= .1 or now-sensor['z1_receipt'] >= .1:
                        raise ValueError('feedback expired')
                    if (not engine.acquired and sensor['motor_health_ready'] and
                            engine.reason == 'B2 startup health window not ready; wait for 3 s stable feedback'):
                        engine.reason = 'B2反馈已就绪，请重新按0起立；早先按键不会自动执行'
                    if key == '0' and not engine.acquired:
                        if not sensor['motor_health_ready']:
                            raise ValueError('B2 startup health window not ready; wait for 3 s stable feedback')
                        engine.pre_acquire(sensor)
                        if args.reference_unfold:
                            check(lib,lib.vd22_select_reference_unfold())
                        elif args.manual_arm:
                            check(lib,lib.vd22_select_manual_arm())
                        elif args.sdk_prepare:
                            check(lib,lib.vd22_select_arm_jointctrl())
                        check(lib,lib.vd22_acquire_checked())
                        # Ownership is already real even if subsequent checks fail.
                        engine.acquired = True
                        engine.reason = ''
                        captured = Command()
                        check(lib,lib.vd22_current_command(ct.byref(captured)))
                        if args.reference_unfold:engine.capture_reference_bounds(np.array(captured.q))
                        last_command = dict(q=np.array(captured.q),leg_kp=np.array(captured.leg_kp),
                                            leg_kd=np.array(captured.leg_kd),mode=1,policy_blend=0.)
                        state, acc = State(), (ct.c_double*3)()
                        check(lib,lib.vd22_sensor_snapshot(ct.byref(state),acc))
                        now = time.monotonic()
                        fresh = dict(sensor,q=np.array(state.q),qd=np.array(state.dq),
                                     gyro_b=np.array(state.omega),
                                     gravity_b=-quaternion_wxyz_to_matrix(state.quaternion)[2],
                                     accelerometer_b_m_s2=np.array(acc),
                                     **pump.force_fields(state),
                                     z1_receipt=state.z1_time,b2_receipt=state.b2_time)
                        if args.sdk_prepare and not args.manual_arm:
                            sdk_wait_started = now
                            engine.s.target = last_command['q'].copy()
                            engine.s.kp = last_command['leg_kp'].copy()
                            engine.s.kd = last_command['leg_kd'].copy()
                            engine.s.transition('sdk_wait',now,'waiting for LOWCMD; captured prone reference only' if args.reference_unfold else 'waiting for JOINTCTRL; captured prone reference only')
                        else:
                            engine.start_acquired(now,fresh)
                        sensor = fresh; deadline = now
                    if args.manual_arm and key == '1' and engine.mode == 'standing' and not manual_arm_enabled:
                        engine.check_target(sensor['q'],measured=True)
                        if not engine.stable(sensor) or max(abs(sensor['qd'][pipe.arm]))>=.12:
                            raise ValueError('manual arm capture requires stationary arm and stable B2')
                        if not guard(sensor['q'],sensor):
                            raise ValueError('manual arm capture clearance rejected')
                        captured=Command()
                        check(lib,lib.vd22_current_command(ct.byref(captured)))
                        for j in pipe.arm:captured.q[j]=sensor['q'][j]
                        captured.arm_dq[:]=[0.]*6
                        check(lib,lib.vd22_enable_manual_arm(ct.byref(captured)))
                        manual_arm_enabled=True
                        last_command=dict(q=np.array(captured.q),leg_kp=np.array(captured.leg_kp),
                            leg_kd=np.array(captured.leg_kd),mode=1,policy_blend=0.,arm_dq=np.zeros(6))
                        engine.s.target=last_command['q'].copy()
                        sdk_wait_started=now
                        engine.s.transition('manual_sdk_wait',now,'captured manual pose; awaiting JOINTCTRL')
                    if args.manual_arm and key in ('1','2'):
                        key=None
                    if sdk_wait_started is not None:
                        from sdk_acquisition import confirmed, feedback_jointctrl_ready
                        sdk_ready_native = (lib.vd22_reference_unfold_ready() if args.reference_unfold else lib.vd22_arm_jointctrl_ready())
                        sdk_ready_feedback = feedback_jointctrl_ready(sensor,now,16 if args.reference_unfold else 2)
                        ready = (1 if sdk_ready_feedback and sensor.get('motor_health_ready')
                                 and not (sensor.get('b2_flags',1)&1) else 0)
                        if sdk_ready_native < 0:ready=-1
                        if args.reference_unfold and (ready<0 or now-sdk_wait_started>=2.):
                            raise ValueError('LOWCMD reference acquisition failed or timed out')
                        if confirmed(now,sdk_wait_started,ready,key,timeout=2. if args.reference_unfold else .5):
                            from sdk_acquisition import AcquisitionSettle
                            sdk_settle = AcquisitionSettle(now,require_prone=not args.manual_arm,
                                expected_mode=16 if args.reference_unfold else 2,
                                minimum_hold_s=5. if args.reference_unfold else 0.)
                            engine.s.transition('sdk_settle',now,'LOWCMD confirmed; 5 s gain ramp and stable hold' if args.reference_unfold else 'JOINTCTRL confirmed; holding captured pose until 0.3 s stationary')
                            sdk_wait_started = None
                    if sdk_settle is not None:
                        engine.check_target(sensor['q'],measured=True)
                        if not guard(sensor['q'],sensor) or not guard(last_command['q'],sensor):
                            raise ValueError('SDK settling mounted-tool clearance rejected')
                        if sdk_settle.update(now,sensor,key):
                            if args.manual_arm:
                                engine.s.transition('stopped',now,'manual pose captured and stationary; holding only, no actor')
                            else:
                                engine.start_acquired(now,sensor)
                            sdk_settle = None
                            sdk_just_acquired = True
                    if args.sdk_stand_only and key in ('1','2'):
                        engine.reason = 'stand-only commissioning: arm unfolding and tracking disabled'
                        key = None
                    if engine.mode == 'standing' and use_motion:pump.enable_motion.set()
                    if not args.prepare_only and (engine.mode in ('ready','tracking')
                            or (engine.mode == 'arm_prepare_vd22' and engine.preparation.phase != 'raising')):
                        try:
                            visual = visual_reference(pipe,pump,packet,sensor,now)
                        except ValueError as exc:
                            visual = None
                            vision_issue = str(exc)
                            # Before entering tracking, a single flickering depth frame must not
                            # permanently latch VD12VisualController; reset so the next valid pair
                            # re-acquires ready. During tracking, keep strict fail-closed latching.
                            if engine.mode != 'tracking':
                                pipe.controller = None
                    command = (last_command if sdk_wait_started is not None or sdk_settle is not None or sdk_just_acquired else
                               engine.tick(now,sensor,key=key,visual=visual,request_down=request_down))
                    if command is not None:
                        send(lib,**command)
                        last_command = command
                except Exception as exc:
                    sdk_wait_started = None
                    sdk_settle = None
                    engine.reason = str(exc)
                    if engine.acquired:
                        if first_acquired_failure is None:
                            first_acquired_failure = str(exc)
                            detail=dict(time=now,reason=str(exc),mode=engine.mode,
                                sdk_wire=sensor.get('sdk_wire'),z1_mode=sensor.get('z1_mode'),
                                native_fault=sensor.get('native_fault'))
                            (out/'first_acquired_failure.json').write_text(json.dumps(detail,indent=2))
                            print('FIRST CONTROL FAILURE: '+json.dumps(detail),flush=True)
                        engine.hold(now,first_acquired_failure)
                        if last_command is not None:
                            if getattr(engine.preparation,'unloaded_reference',None) is not None:
                                last_command = dict(engine.command(),arm_dq=np.zeros(6))
                            else:
                                engine.s.target = last_command['q'].copy()
                                engine.s.kp = last_command['leg_kp'].copy()
                                engine.s.kd = last_command['leg_kd'].copy()
                                last_command = dict(last_command,arm_dq=np.zeros(6))
                            send(lib,**last_command)
                        # If no valid command was ever submitted, do not invent
                        # a hold. Native watchdog handles its captured start.
                    elif sensor.get('fault'):
                        detail=dict(z1_error=sensor.get('z1_error',np.zeros(6,dtype=int)).tolist(),
                                    z1_temperature=sensor.get('z1_temperature',np.full(6,-1,dtype=int)).tolist(),
                                    z1_connected=sensor.get('z1_connected',np.zeros(6,dtype=int)).tolist(),
                                    b2_motor_fault=sensor.get('b2_motor_fault',np.zeros(12,dtype=np.uint32)).tolist(),
                                    b2_motor_lost=sensor.get('b2_motor_lost',np.zeros(12,dtype=np.uint32)).tolist(),
                                    native_fault=sensor.get('native_fault'),z1_mode=sensor.get('z1_mode'),
                                    ownership_acquired=False)
                        (out/'pre_acquisition_fault.json').write_text(json.dumps(detail,indent=2))
                        print('接管前执行器故障；未获取运动控制权，原始详情已写入 pre_acquisition_fault.json：'
                              +json.dumps(detail,ensure_ascii=False),flush=True)
                        raise RuntimeError('pre-acquisition actuator fault; ownership was not acquired: '+str(exc)) from exc
                    elif key == '9':break
                    if not engine.acquired and pump.error:raise
                timing = control_diagnostics(vision_message, now, issue=vision_issue, used=visual is not None)
                rear_pts = (packet.get('rear', {}).get('points_b') if isinstance(packet, dict) else None) or []
                rear_xr = [float(min(p[0] for p in rear_pts)), float(max(p[0] for p in rear_pts))] if rear_pts else None
                rear_yr = [float(min(p[1] for p in rear_pts)), float(max(p[1] for p in rear_pts))] if rear_pts else None
                row = dict(time=now,mode=engine.mode,reason=engine.reason,
                           prepare_only=args.prepare_only,actor_loaded=pipe.actor is not None,
                           motion_history_enabled=pump.enable_motion.is_set(),
                           camera_pair_valid=bool(packet is not None and packet.get('valid')),
                           arm_phase=engine.preparation.phase,vision_valid=visual is not None,
                           rear_points_x_range=rear_xr,rear_points_y_range=rear_yr,
                           rear_component_fallback=(packet.get('rear', {}).get('rear_component_fallback')
                                                    if isinstance(packet, dict) else None),
                           **timing,
                           vision_issue=vision_issue,
                           visual_status=None if visual is None else visual['source_status'],
                           motion_error=pump.motion_error,clearance=guard.last,
                           z1_receipt=sensor['z1_receipt'],b2_receipt=sensor['b2_receipt'],
                           sdk_prepare=args.sdk_prepare,
                           reference_unfold=args.reference_unfold,
                           sdk_wire=sensor.get('sdk_wire'),
                           first_acquired_failure=first_acquired_failure,
                           motor_health_ready=sensor.get('motor_health_ready'),
                           motor_health_latched=sensor.get('motor_health_latched'),
                           b2_flags=sensor.get('b2_flags'),
                           motor_frequency=sensor.get('motor_frequency',np.zeros(12)).tolist(),
                           lost_baseline=sensor.get('lost_baseline',np.zeros(12)).tolist(),
                           sdk_jointctrl_ready_native=sdk_ready_native,
                           sdk_jointctrl_ready_feedback=sdk_ready_feedback,
                           native_fault=sensor.get('native_fault'),
                           z1_mode=sensor.get('z1_mode'),
                           z1_error=sensor.get('z1_error',np.zeros(6,dtype=int)).tolist(),
                           z1_temperature=sensor.get('z1_temperature',np.full(6,-1,dtype=int)).tolist(),
                           z1_connected=sensor.get('z1_connected',np.zeros(6,dtype=int)).tolist(),
                           b2_motor_fault=sensor.get('b2_motor_fault',np.zeros(12,dtype=np.uint32)).tolist(),
                           b2_motor_lost=sensor.get('b2_motor_lost',np.zeros(12,dtype=np.uint32)).tolist(),
                           leg_fault=sensor.get('leg_fault'),arm_fault=sensor.get('arm_fault'),
                           q=sensor['q'].tolist(),qd=sensor['qd'].tolist(),
                           z1_tau_nm=sensor['tau'][pipe.arm].tolist(),
                           command=None if last_command is None else last_command['q'].tolist(),
                           arm_velocity_command=None if last_command is None else
                               np.asarray(last_command.get('arm_dq',np.zeros(6))).tolist())
                log.write(json.dumps(row,allow_nan=False)+'\n')
                if now-notice >= 1:
                    log.flush()
                    hardware = ('PRE-ACQUISITION FAULT: not acquired; do not press 0/1; '
                                if sensor.get('fault') and not engine.acquired else
                                'ACTUATOR FAULT: held does not mean physical holding; ' if sensor.get('fault') else '')
                    print(f"{hardware}{engine.mode} / {engine.preparation.phase}: {engine.reason or engine.s.message}; vision={vision_issue or 'packet available'}",flush=True)
                    notice = now
                if not engine.acquired and (terminal_lost or key == '9'):break
                deadline += .02
                time.sleep(max(0.,deadline-time.monotonic()))
                if time.monotonic()-deadline > .02:deadline = time.monotonic()
    finally:
        # An unrelated logging/UI exception must not silently drop loaded arm
        # position control. Keep the last native-accepted reference until the
        # operator explicitly confirms supported PASSIVE exit. Native faults
        # retain their own watchdog semantics; this is not a power-loss brake.
        if engine.acquired and not release_confirmed and not signals.exit.is_set():
            if last_command is not None:last_command=dict(last_command,arm_dq=np.zeros(6))
            print('执行循环中止：保持最后参考。现场保护后Ctrl+C退出，或双P释放。',flush=True)
            until = 0.
            while True:
                if signals.exit.is_set():break
                try:
                    key = keys.poll()
                except (EOFError,OSError):
                    key = None
                now = time.monotonic()
                if key == 'P':
                    if now <= until:break
                    until = now+3
                if last_command is not None:
                    try:send(lib,**last_command)
                    except Exception:pass
                time.sleep(.02)
        stop.set();pump.stop.set()
        if pump.thread.ident is not None:pump.thread.join(2)
        # Release native ownership before waiting for camera/process cleanup.
        if opened:lib.vd2_close()
        if camera.pid is not None:
            camera.join(3)
            if camera.is_alive():camera.terminate();camera.join(2)
        # These queues carry disposable vision telemetry, not actuator commands.
        # Consumers are stopped: do not wait for an undrained feeder at atexit.
        for telemetry_queue in (incoming, outgoing):
            telemetry_queue.cancel_join_thread()
            telemetry_queue.close()
        if controller_process is not None and controller_process.poll() is None:
            controller_process.send_signal(signal.SIGINT)
            try:controller_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print('已请求本程序启动的 z1_ctrl 退出，但未确认退出；没有强杀。',flush=True)
        if controller_log is not None:controller_log.close()
        try:keys.close()
        except OSError:pass
        for sig, handler in old_handlers.items():signal.signal(sig,handler)
        lockfile.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true')
    group.add_argument('--run',action='store_true')
    parser.add_argument('--supported-passive',action='store_true',help='fixture supports arm/tool during initial handshake')
    parser.add_argument('--prepare-only',action='store_true',help='0/1/9 only; hold raised pose, no actor, visual servo or leg odometry')
    parser.add_argument('--sdk-prepare',action='store_true',help='candidate JOINTCTRL preparation; requires --prepare-only')
    parser.add_argument('--sdk-stand-only',action='store_true',help='first commissioning step: 0/9 only; no unfolding')
    parser.add_argument('--sdk-arm-cycle',action='store_true',help='candidate raised unfold and return; no cameras or tracking')
    parser.add_argument('--manual-arm',action='store_true',help='0 legs with PASSIVE arm; 1 capture stationary arm; no automatic lowering')
    parser.add_argument('--reference-unfold',action='store_true',help='V12 LOWCMD half-gain position preparation; requires sdk-arm-cycle')
    parser.add_argument('--level-ground-confirmed',action='store_true',help='clear level floor below base origin; no raised obstacles in tool sweep')
    parser.add_argument('--interface',default='eth0')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--display',action='store_true')
    parser.add_argument('--controller-dir',type=Path,default=Path('/home/unitree/z1_controller/build'))
    parser.add_argument('--foot-order',type=lambda x:list(map(int,x.split(','))))
    parser.add_argument('--newtons-per-count',type=float)
    args = parser.parse_args()
    if args.sdk_prepare and not args.prepare_only and not args.reference_unfold:
        parser.error('--sdk-prepare without --reference-unfold requires --prepare-only; JOINTCTRL->LOWCMD handover is disabled')
    if args.sdk_stand_only and not args.sdk_prepare:
        parser.error('--sdk-stand-only requires --sdk-prepare')
    if args.sdk_arm_cycle and (not args.sdk_prepare or args.sdk_stand_only):
        parser.error('--sdk-arm-cycle requires --sdk-prepare and excludes --sdk-stand-only')
    if args.manual_arm and (not args.sdk_prepare or args.sdk_stand_only or args.sdk_arm_cycle):
        parser.error('--manual-arm requires --sdk-prepare, without stand-only or arm-cycle')
    if args.reference_unfold and (not args.sdk_arm_cycle or not args.sdk_prepare or args.manual_arm):
        parser.error('--reference-unfold requires --sdk-prepare --sdk-arm-cycle; no manual-arm')
    if args.prepare_only and not args.run:
        parser.error('--prepare-only requires --run; --check already tests both state machines offline')
    if args.run and not args.supported_passive:
        parser.error('--run requires --supported-passive for initial Z1 handshake')
    if args.run and args.prepare_only and not args.level_ground_confirmed:
        parser.error('--prepare-only requires --level-ground-confirmed for the conservative above-base clearance check')
    foot_given = args.foot_order is not None or args.newtons_per_count is not None
    if args.run and not args.prepare_only and (foot_given or not args.reference_unfold):
        if (args.foot_order is None or sorted(args.foot_order)!=[0,1,2,3] or args.newtons_per_count is None
                or not np.isfinite(args.newtons_per_count) or args.newtons_per_count<=0):
            parser.error('--run needs --supported-passive and measured foot-order/newtons-per-count')
    verify_bundle()
    torch.set_num_threads(1)
    pipe = Pipeline(args.device,load_actor=not args.prepare_only)
    if tuple(pipe.cfg['joint_names']) != JOINTS:
        raise ValueError('VD22 actor/native joint order differs from historical support controller')
    if pipe.actor is not None:
        for _ in range(5):pipe.infer(np.zeros(70,dtype=np.float32))
    geometry = MountedClearance(ROOT/'model/robot.urdf',pipe.cfg['joint_names'])
    native = library()
    getattr(native,'vd22_acquire_checked')
    if args.check:
        # With no native IO opened, these must fail before any SDK construction
        # or MotionSwitcher RPC. No fabricated live feedback is injected.
        if native.vd22_acquire_checked() == 0:
            raise RuntimeError('acquisition accepted absent feedback')
        captured = Command()
        native.vd22_current_command.argtypes = [ct.POINTER(Command)]
        if native.vd22_current_command(ct.byref(captured)) == 0:
            raise RuntimeError('hold snapshot accepted without ownership')
        from board import offline
        offline(pipe)
        import unittest
        os.environ['VD22_TEST_BUNDLE'] = str(ROOT)
        suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_vd22_*.py')
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        if not result.wasSuccessful() or result.testsRun < 13 or result.skipped:
            raise RuntimeError('runtime reference/command projection checks incomplete')
        print(json.dumps(dict(runtime='VD22 0/1/2/9 entry imported',robot_io=False,
                              runtime_tests=result.testsRun,
                              collision_primitives=len(geometry.parts),hardware_qualified=False)))
    else:
        topology = json.loads((ROOT/'config/b2_pc4.json').read_text())
        run(pipe,args,topology)


if __name__ == '__main__':
    main()

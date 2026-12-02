"""VD22 hardware state machine, independent of transport and terminal I/O.

Uses the historical B2 support/gain transitions. One caller owns motor writes.
Stand-only may lower folded legs on an explicit operator request. Faults hold.
"""
import numpy as np

from control import Session, ARM, LEGS, STAND, STAND_KP, STAND_KD
from arm_preparation import ArmPreparation, ReferencePreparation
from vd1_control import build_actor_observation

# Ceiling on captured-frame age for vision tracking. The RGB-D frame is
# transported from capture time to control time by SensorMotionHistory.
# The controller stale_timeout_s=1.0 is not an accuracy guarantee. This gate
# is provisional pending measured latency and compensated-motion validation.
# Offline front+rear processing took ~0.35-0.43 s (CPU_REVIEW_20261121).
# Set the eventual budget from actual frame ages and control validation.
from vision_timing import VISION_MAX_CAPTURE_AGE_S


class LiveControl:
    def __init__(self, pipeline, bounds, guard, *, prepare_only=False, stand_only=False, arm_cycle=False):
        self.pipe, self.bounds, self.guard = pipeline, np.asarray(bounds), guard
        self.s = Session()
        self.acquired = False
        self.nominal_bounds=self.bounds.copy()
        self.reference_bounds_captured=False
        self.last = None
        self.tool_pose = None
        self.last_base = np.zeros(3)
        self.reason = ''
        self.preparation = pipeline.preparation
        self.leg_action_clip = None
        self._instability_ticks = 0
        if isinstance(self.preparation, ReferencePreparation):
            self.s.return_stand_tol = .22
            self.s.ramp_stand_gains_on_getup = True
            self.s.return_stand_torque_equiv = True
            self.leg_action_clip = 4.0
        self.brake_start = None
        self.prepare_only = bool(prepare_only)
        self.stand_only = bool(stand_only)
        self.arm_cycle = bool(arm_cycle)
        if self.arm_cycle and self.stand_only:
            raise ValueError('arm-cycle excludes stand-only')
        if self.arm_cycle and not self.prepare_only and not isinstance(self.preparation, ReferencePreparation):
            raise ValueError('full-mode arm-cycle requires ReferencePreparation')
        if self.stand_only and not self.prepare_only:
            raise ValueError('stand-only lowering requires prepare-only')

    @property
    def mode(self):
        return self.s.mode

    def check_target(self, q, *, measured=False, startup=False):
        q = np.asarray(q)
        if q.shape != (18,) or not np.isfinite(q).all():
            raise ValueError('invalid 18-axis target')
        bounds=self.bounds.copy()
        if isinstance(self.preparation,ReferencePreparation) and (measured or startup):
            tol=.20 if startup else .01
            bounds[ARM,0]-=tol;bounds[ARM,1]+=tol
        if np.any(q < bounds[:,0]-1e-12) or np.any(q > bounds[:,1]+1e-12):
            raise ValueError('target outside model limits; acquisition refused without clipping')

    def capture_reference_bounds(self,q):
        if not isinstance(self.preparation,ReferencePreparation):return
        if self.reference_bounds_captured:raise ValueError('reference start already captured')
        self.check_target(q,startup=True)
        self.bounds[ARM,0]=np.minimum(self.nominal_bounds[ARM,0],q[ARM])
        self.bounds[ARM,1]=np.maximum(self.nominal_bounds[ARM,1],q[ARM])
        self.preparation.entry_bounds=self.bounds[ARM].copy()
        self.s.target[ARM]=np.asarray(q,dtype=float)[ARM].copy()
        self.reference_bounds_captured=True

    def pre_acquire(self, sensor):
        q, qd = sensor['q'], sensor['qd']
        self.check_target(q,measured=True,startup=not self.reference_bounds_captured)
        if not np.all(q[[9,10,11,12]] < -2.) or max(abs(qd)) >= .2:
            raise ValueError('0 requires a stationary prone start')
        if not self.guard(q, sensor):
            raise ValueError('initial mounted-tool clearance rejected')

    def start_acquired(self, now, sensor):
        # Called only after successful native ownership acquisition and a fresh
        # post-RPC sample. The pre-check must also be run before the RPC.
        self.pre_acquire(sensor)
        if self.mode not in ('idle', 'sdk_wait', 'sdk_settle'):
            raise ValueError('stand entry is allowed only from idle or SDK acquisition wait')
        self.acquired = True
        # Session's historical stand event accepts idle only. sdk_wait means
        # ownership acquired but no stand trajectory has been started yet.
        if self.mode in ('sdk_wait', 'sdk_settle'):
            self.s.transition('idle', now, 'SDK acknowledged; entering stand trajectory')
        start=sensor['q'].copy()
        if self.reference_bounds_captured:
            start[ARM]=self.s.target[ARM] # preserve native captured arm target through stand entry
        self.s.event('stand', now, start)
        self.last = now

    def hold(self, now, reason):
        self.reason = str(reason)
        self.preparation.stop(str(reason))
        self.s.ready = False
        self.last = now
        self.s.transition('held', now, str(reason))

    @staticmethod
    def stable(sensor):
        return (max(abs(sensor['qd'][LEGS])) < .2 and
                np.linalg.norm(sensor['gyro_b']) < .3 and sensor['gravity_b'][2] < -.92)

    def _clearance(self, sensor):
        def valid(arm):
            full = sensor['q'].copy()
            full[ARM] = arm
            return self.guard(full, sensor)
        return valid

    def tick(self, now, sensor, *, key=None, visual=None, request_down=False):
        """Return one command or None before ownership. Never open/close SDK."""
        if not self.acquired:
            return None
        previous = self.command()
        try:
            max_dt = .100001 if isinstance(self.preparation, ReferencePreparation) else .040001
            if self.last is None or not 0 <= now-self.last <= max_dt:
                raise ValueError('control loop missed deadline')
            self.last = now
            q, qd = sensor['q'], sensor['qd']
            self.check_target(q,measured=True)
            if not 0 <= now-sensor['z1_receipt'] < .1 or not 0 <= now-sensor['b2_receipt'] < .1:
                raise ValueError('actuator feedback expired')
            if sensor.get('fault') or sensor.get('repeated_moving_feedback'):
                raise ValueError('actuator fault or repeated moving feedback')
            if key == '9':
                is_ref = isinstance(self.preparation, ReferencePreparation)
                can_retract = (self.mode in ('staging_hold', 'ready', 'stopped')
                               or (self.mode == 'arm_prepare_vd22'
                                   and self.preparation.phase == 'await_visual'))
                if self.arm_cycle and request_down and is_ref and self.mode == 'held':
                    if self.s.prone is not None and self.stable(sensor):
                        if (np.max(np.abs(q[ARM] - self.s.prone[ARM])) <= .05
                                and np.max(np.abs(self.s.target[ARM] - self.s.prone[ARM])) <= .01
                                and np.max(np.abs(qd[ARM])) < .2):
                            end = self.s.target.copy()
                            end[LEGS] = self.s.prone[LEGS]
                            self.check_target(end)
                            if not self.guard(end, sensor):
                                raise ValueError('prone target mounted-tool clearance rejected')
                            self.reason = ''
                            self.s.ready = False
                            self.s.move('lowering', now, end, '9/B: lower from held to prone')
                            return self.command()
                        can_retract = True
                if self.arm_cycle and request_down and can_retract:
                    self.preparation = type(self.preparation)(self.preparation.tool)
                    if is_ref:
                        self.preparation.entry_bounds=self.bounds[ARM].copy()
                    self.preparation.begin(now, q[ARM], qd[ARM],
                        feedback_time=sensor['z1_receipt'], standing=self.stable(sensor),
                        clearance=self._clearance(sensor), goal=self.s.prone[ARM])
                    self.reason = ''
                    self.s.target[ARM] = self.preparation.reference.copy()
                    self.s.transition('arm_return_vd22', now, '9/B: return arm before lowering legs')
                    return self.command()
                elif self.arm_cycle and request_down and self.mode == 'arm_return_vd22':
                    pass
                elif (self.stand_only or self.arm_cycle) and request_down and self.mode == 'standing':
                    if not self.stable(sensor):
                        raise ValueError('lowering requires settled standing feedback')
                    if (self.s.prone is None or
                            np.max(np.abs(qd[ARM])) >= .2 or
                            np.max(np.abs(q[ARM]-self.s.prone[ARM])) > .05 or
                            np.max(np.abs(self.s.target[ARM]-self.s.prone[ARM])) > .01):
                        raise ValueError('lowering requires arm retained at captured stowed pose')
                    end = self.s.target.copy()
                    end[LEGS] = self.s.prone[LEGS]
                    self.check_target(end)
                    if not self.guard(end, sensor):
                        raise ValueError('prone target mounted-tool clearance rejected')
                    self.s.ready = False
                    self.s.move('lowering', now, end, '9: smooth folded-arm descent to captured prone legs')
                elif (self.stand_only or self.arm_cycle) and request_down and self.mode in ('lowering','prone_hold'):
                    pass  # Repeated 9 must not restart the descent timer.
                elif self.mode == 'tracking':
                    self.s.event('stop', now, q)
                    self.brake_start = now
                elif self.mode not in ('braking', 'return_stand', 'stopped', 'held'):
                    self.hold(now, 'operator stop: hold current reference')
            if self.mode == 'held':
                return self.command()
            if self.mode == 'arm_return_vd22':
                extra = (dict(tau=np.asarray(sensor['tau'], dtype=float)[ARM])
                         if isinstance(self.preparation, ReferencePreparation)
                         and sensor.get('tau') is not None else {})
                self.s.target[ARM] = self.preparation.tick(now,q[ARM],qd[ARM],
                    feedback_time=sensor['z1_receipt'],standing=self.stable(sensor),
                    clearance=self._clearance(sensor),**extra)
                if self.preparation.phase == 'await_visual':
                    end = self.s.target.copy()
                    end[LEGS] = self.s.prone[LEGS]
                    self.check_target(end)
                    if not self.guard(end,sensor):
                        raise ValueError('returned-arm prone clearance rejected')
                    self.s.move('lowering',now,end,'arm arrived; smooth descent to prone')
                return self.command()
            if self.prepare_only:
                if self.mode in ('tracking','braking','return_stand'):
                    raise ValueError('tracking state forbidden in prepare-only mode')
                visual = None
                if key == '2':
                    self.reason = 'prepare-only: tracking disabled; hold raised staging pose'
                    key = None
            if key == '1' and self.mode == 'standing':
                # Match V12: unfold from fresh feedback at the keypress, not
                # the target captured before standing. Native slew still applies.
                arm_start=q[ARM]
                self.preparation.begin(now, arm_start, qd[ARM],
                    feedback_time=sensor['z1_receipt'], standing=self.stable(sensor),
                    clearance=self._clearance(sensor))
                self.s.transition('arm_prepare_vd22', now, 'raised staging then rear visual alignment')
                # The first reference is the measured start, without a time step.
                self.s.target[ARM] = self.preparation.reference
                return self.command()
            if self.mode in ('arm_prepare_vd22', 'ready', 'staging_hold'):
                extra = (dict(tau=np.asarray(sensor['tau'], dtype=float)[ARM])
                         if isinstance(self.preparation, ReferencePreparation)
                         and sensor.get('tau') is not None else {})
                self.s.target[ARM] = self.preparation.tick(now, q[ARM], qd[ARM],
                    feedback_time=sensor['z1_receipt'], standing=self.stable(sensor),
                    clearance=self._clearance(sensor), visual=visual, **extra)
                self.s.mode = ('staging_hold' if self.prepare_only and self.preparation.phase=='await_visual'
                               else 'ready' if self.preparation.ready else 'arm_prepare_vd22')
                if not self.prepare_only and key == '2' and self.s.mode == 'ready' and visual is not None:
                    self.s.entry_target = self.s.target.copy()
                    self.s.policy_started = now
                    self.s.policy_entry_kp = self.s.kp.copy()
                    self.s.policy_entry_kd = self.s.kd.copy()
                    self.s.brake_arm_target = None
                    self.pipe.previous = np.zeros(18)
                    if hasattr(self.pipe, 'reset_tracking_startup'):
                        anchored = self.pipe.reset_tracking_startup(sensor)
                        if anchored is not None:
                            self.tool_pose = np.asarray(anchored, dtype=float)
                    self._instability_ticks = 0
                    self.s.transition('tracking', now, 'VD22 dual-camera tracking')
            if self.mode == 'tracking':
                instability = False
                if self.leg_action_clip is not None:
                    max_leg_qd = float(np.max(np.abs(qd[LEGS])))
                    gz = float(sensor['gravity_b'][2])
                    if max_leg_qd > 16.0 or gz > -.78:
                        instability = True
                    elif max_leg_qd > 11.5 or gz > -.88:
                        self._instability_ticks += 1
                        if self._instability_ticks >= 4:
                            instability = True
                    else:
                        self._instability_ticks = 0
                if (instability or visual is None or not visual.get('valid')
                        or not np.isfinite(visual['capture_time'])
                        or not 0 <= now-visual['capture_time'] <= VISION_MAX_CAPTURE_AGE_S):
                    self.s.event('stop', now, q)
                    self.brake_start = now
                else:
                    if now > self.s.policy_started or self.tool_pose is None:
                        self.tool_pose = np.asarray(visual['tool_pose_b'])
                    # Same 2 s speed ramp as the existing VD22 deployment.
                    ramp = np.clip((now-self.s.policy_started)/2., 0., 1.)
                    self.last_base = np.asarray(visual['base_command_b'])*ramp
                    self.s.brake_velocity = self.last_base.copy()
            before = self.mode
            if self.mode not in ('arm_prepare_vd22', 'ready', 'held', 'stopped', 'staging_hold'):
                self.s.advance(now, q, qd, sensor['gyro_b'], sensor['gravity_b'])
            if (self.stand_only or self.arm_cycle) and before == 'lowering' and self.mode == 'idle':
                self.s.transition('prone_hold', now, 'prone arrived; position hold, no automatic PASSIVE')
            if before == 'return_stand' and self.mode == 'ready':
                self.s.transition('stopped', now, 'standing hold; tracking stopped, arm retained')
                self.s.ready = False
            if self.mode == 'fault':
                raise ValueError(self.s.message)
            if self.mode in ('tracking', 'braking'):
                base = self.last_base if self.mode == 'tracking' else self.s.brake_velocity
                if self.tool_pose is None:
                    raise ValueError('no measured work target for policy')
                obs = build_actor_observation(base, self.tool_pose, sensor['gyro_b'], sensor['gravity_b'],
                    q, qd, self.pipe.q0, self.pipe.previous)
                act, target = self.pipe.infer(obs)
                if self.leg_action_clip is not None:
                    act = np.asarray(act, dtype=float).copy()
                    act[LEGS] = np.clip(act[LEGS], -self.leg_action_clip, self.leg_action_clip)
                    target = np.asarray(target, dtype=float).copy()
                    target[LEGS] = self.pipe.q0[LEGS] + .25 * act[LEGS]
                self.pipe.previous = act
                target = np.clip(target, self.bounds[:,0], self.bounds[:,1])
                self.s.actor_target(target, now)
                self.s.policy_gains(now)
            self.check_target(self.s.target)
            if not self.guard(q, sensor) or not self.guard(self.s.target, sensor):
                raise ValueError('mounted-tool clearance rejected')
            return self.command()
        except Exception as exc:
            # Caller must keep refreshing the last submitted command, not a
            # candidate that failed its final geometry/limit check. Only an
            # explicit stall/overload relief target verified against bounds and
            # clearance may replace the arm target to unload a jammed actuator.
            self.s.target = previous['q'].copy()
            unloaded = getattr(self.preparation, 'unloaded_reference', None)
            if unloaded is not None:
                relieved = self.s.target.copy()
                relieved[ARM] = unloaded
                try:
                    self.check_target(relieved)
                    if self.guard(relieved, sensor):
                        self.s.target = relieved
                except Exception:
                    pass
            self.s.kp, self.s.kd = previous['leg_kp'], previous['leg_kd']
            self.hold(now, str(exc))
            raise

    def command(self):
        return dict(q=self.s.target.copy(), leg_kp=self.s.kp.copy(),
                    leg_kd=self.s.kd.copy(), mode=1, policy_blend=0.,
                    arm_dq=(self.preparation.velocity.copy() if self.prepare_only and
                        self.mode in ('arm_prepare_vd22','arm_return_vd22') else np.zeros(6)))

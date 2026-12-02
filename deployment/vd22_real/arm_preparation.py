"""Board-side arm preparation references; consumed by the existing single writer.

No SDK construction, PASSIVE handshake or B2 command publication here.
All timestamps use the caller's monotonic clock. Geometry checks must use the
actual tool model; a true return value is not supplied by this module.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from vision_timing import VISION_MAX_CAPTURE_AGE_S


# scripts/vd22_lifecycle.py: raised staging pose before rear visual alignment.
STAGING = np.array([0., 1.50, -1.50, .55, 0., 0.])
# Real-hardware-calibrated open-loop hover work pose from r4 (live_bjmfmz1d)
# touchdown/lift-off telemetry: physical lift-off occurs at cmd_q2 ~= 2.038
# (actual q2 ~= 2.146), while cmd = [0, 2.00, -1.50, 0.28, 0, 0] hovers ~30-40 mm
# above the real floor with low elbow load (measured tau3 ~= -7..-9 Nm, cooling
# Motor 3 instead of holding it saturated at -27.4 Nm horizontally).
WORK_HOVER = np.array([0., 2.00, -1.50, .28, 0., 0.])
# Historical V12 endpoints retained for provenance/tests; no longer used as
# low-clearance transit waypoints (V12_UNFOLDED droops below the floor under
# half-gain gravity load on real stands).
V12_ORIGINAL = np.array([0., 2.3723963393653635, -1.490672055817657,
                        .2674504965705511, 0., 0.])
V12_UNFOLDED = V12_ORIGINAL + np.array([0., 0., 0., -.16, 0., 0.])
PREPARE_MAX_SPEED = .08  # reference bound, NOT an actuator torque limit
PREPARE_MAX_ACCEL = .04  # nominal curve; rate slew adds at most .06 rad/s²


class ArmPreparation:
    def __init__(self, tool):
        self.tool = tool
        self.phase = 'idle'
        self.reference = None
        self.velocity = np.zeros(6)
        self.reason = None
        self.last = None
        self.quiet_since = None
        self.sequence = None
        self.accepted = 0

    def _vector(self, value):
        q = np.asarray(value, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('expected six finite arm values')
        return q

    def _bounded(self, q):
        if np.any(q < self.tool.limits[:, 0]) or np.any(q > self.tool.limits[:, 1]):
            raise ValueError('arm reference outside model limits; no startup clipping')

    def stop(self, reason='operator stop'):
        # Preserve the reference for the existing position-hold writer. Do not
        # switch the controller to PASSIVE and do not resume on the next frame.
        self.phase, self.reason = 'held', reason
        self.velocity[:] = 0.
        self.accepted = 0

    def begin(self, now, q, qd, *, feedback_time, standing, clearance, goal=None):
        if self.phase != 'idle':
            raise ValueError('preparation already started; held sessions cannot auto-resume')
        q, qd = self._vector(q), self._vector(qd)
        if not np.isfinite([now, feedback_time]).all() or not 0 <= now-feedback_time <= .1:
            raise ValueError('fresh feedback required')
        if not standing or max(abs(qd)) > .12:
            raise ValueError('measured stable stand required')
        self._bounded(q)
        self.goal = self._vector(STAGING if goal is None else goal).copy()
        self._bounded(self.goal)
        if not clearance(q):
            raise ValueError('initial tool clearance rejected')
        self.origin = q.copy()
        self.preflight_index = 0
        self.reference = q.copy()
        self.velocity[:] = 0.
        delta = max(abs(self.goal-q))
        # Cubic interpolation: max |q'|=1.5*delta/T, |q''|=6*delta/T².
        # Lower dynamic demand without claiming to limit static motor torque.
        self.duration = max(6., 1.5*delta/PREPARE_MAX_SPEED,
                            np.sqrt(6*delta/PREPARE_MAX_ACCEL))
        self.started = self.last = float(now)
        self.progress_time = 0.
        self.progress_rate = 0.
        self.stall_since = None
        self.phase = 'raising'

    def tick(self, now, q, qd, *, feedback_time, standing, clearance,
             visual=None, stop=False):
        if self.reference is None:
            raise ValueError('begin required before tick')
        if stop:
            self.stop()
        if self.phase == 'held':
            return self.reference.copy()
        try:
            q, qd = self._vector(q), self._vector(qd)
            if not np.isfinite([now, feedback_time]).all():
                raise ValueError('nonfinite feedback clock')
            dt = now-self.last
            if not 0 < dt <= .040001 or not 0 <= now-feedback_time <= .1:
                raise ValueError('feedback/control timing interrupted')
            if not standing:
                raise ValueError('base no longer stable')
            self._bounded(q)
            if max(abs(q-self.reference)) > .15:
                raise ValueError('arm following error exceeds 0.15 rad')
            if not clearance(q):
                raise ValueError('measured tool clearance rejected')
            if self.phase == 'raising' and self.preflight_index <= 100:
                # Spread the full-path audit across control ticks; never block
                # the native command heartbeat with 101 geometry evaluations.
                u = self.preflight_index/100.
                if not clearance(self.origin+(self.goal-self.origin)*u):
                    raise ValueError('arm path clearance rejected before motion')
                self.preflight_index += 1
                self.started = self.last = float(now)
                self.velocity[:] = 0.
                return self.reference.copy()
            candidate = self.reference.copy()
            velocity = np.zeros(6)
            if self.phase == 'raising':
                error = float(max(abs(q-self.reference)))
                wanted = float(np.clip((.04-error)/.025, 0., 1.))
                previous_rate = self.progress_rate
                self.progress_rate += float(np.clip(wanted-previous_rate,-.75*dt,.75*dt))
                self.progress_time = min(self.duration,self.progress_time+
                    .5*(previous_rate+self.progress_rate)*dt)
                u = self.progress_time/self.duration
                candidate = self.origin+(self.goal-self.origin)*u*u*(3-2*u)
                velocity = (self.goal-self.origin)*6*u*(1-u)/self.duration*self.progress_rate
                stalled = self.progress_rate < .05 and error >= .038
                self.stall_since = (now if self.stall_since is None else self.stall_since) if stalled else None
                if self.stall_since is not None and now-self.stall_since >= .5:
                    raise ValueError('arm cannot follow slowed reference; no automatic retry')
                quiet = u >= 1 and max(abs(q-self.goal)) <= .05 and max(abs(qd)) < .12
                self.quiet_since = (now if self.quiet_since is None else self.quiet_since) if quiet else None
                if self.quiet_since is not None and now-self.quiet_since >= .3:
                    self.phase = 'await_visual'
                elif now-self.started > 3*self.duration+4:
                    raise ValueError('staging did not arrive')
            elif self.phase in ('await_visual', 'aligning', 'ready'):
                valid = (visual is not None and visual.get('valid') is True
                         and visual.get('directly_observed') is True)
                if valid:
                    stamp = float(visual['capture_time'])
                    valid = np.isfinite(stamp) and 0 <= now-stamp <= VISION_MAX_CAPTURE_AGE_S
                if not valid:
                    self.accepted = 0
                    if self.phase in ('aligning', 'ready'):
                        raise ValueError('rear direct observation lost or stale')
                else:
                    pose = np.asarray(visual['tool_pose_b'], dtype=float)
                    plane = np.asarray(visual['ground_plane_b'], dtype=float)
                    # LoadedTool implements the same raised lateral approach
                    # and damped IK as the simulation, using encoder FK.
                    desired = self.tool.align_reference(q, qd, self.reference, pose, plane)
                    candidate += np.clip(desired-self.reference, -.35*dt, .35*dt)
                    p, R = self.tool.pose(q)
                    angle = Rotation.from_matrix(Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()@R.T).magnitude()
                    arrived = (visual.get('startup_blend', 0.) >= .99999
                               and np.linalg.norm(pose[:3]-p) <= .020
                               and angle < .08 and max(abs(qd)) < .12)
                    seq = int(visual['sequence'])
                    if self.sequence is not None and seq < self.sequence:
                        raise ValueError('rear sequence went backwards')
                    if not arrived:
                        self.accepted = 0
                    elif self.sequence is None or seq > self.sequence:
                        self.accepted += 1
                    self.sequence = seq
                    self.phase = 'ready' if self.accepted >= 5 else 'aligning'
            self._bounded(candidate)
            if not clearance(candidate):
                raise ValueError('proposed tool clearance rejected')
            self.reference = candidate
            self.velocity = velocity
            self.last = float(now)
            return candidate.copy()
        except Exception as exc:
            self.stop(str(exc))
            raise

    @property
    def ready(self):
        return self.phase == 'ready'


class ReferencePreparation(ArmPreparation):
    """Single-stage 5 s unfold to calibrated WORK_HOVER and direct 5 s retract.

    Uses the V12 LOWCMD half-gain position owner (no RL/torque-follow migration).
    Going directly stowed <-> WORK_HOVER in ~5 s (peak speed <= 0.62 rad/s,
    matching mature V12) keeps Motor 3 (joint3) thermal exposure below V12's
    validated 6 s unfold while stopping ~30-40 mm above the real ground
    (calibrated from r4 lift-off telemetry) so it neither touches the floor
    nor lingers horizontally at -27.4 Nm on joint3.
    """
    offset = np.zeros(6)
    UNFOLD_MAX_SPEED = .62
    RETRACT_MAX_SPEED = .62
    STALL_ERROR_RAD = .14
    STALL_SPEED_RAD_S = .05
    STALL_HOLD_S = 1.8
    # Per-joint sustained torque guard: single-motor joints stay below 27.4 Nm alarm,
    # dual-motor shoulder j2 stays below 51.5 Nm overheat.
    TORQUE_GUARD_NM = np.array([26.0, 46.0, 26.0, 26.0, 26.0, 26.0])
    TORQUE_HOLD_S = 1.5

    def _bounded(self, q):
        bounds = getattr(self, 'entry_bounds', self.tool.limits)
        if np.any(q < bounds[:, 0] - 1e-12) or np.any(q > bounds[:, 1] + 1e-12):
            raise ValueError('reference outside captured start envelope')

    def curve(self, u):
        return (self.origin + (self.goal - self.origin) * u * u * (3 - 2 * u)
                + self.segment_offset * np.sin(np.pi * u) ** 2)

    def _segment(self, origin, goal, max_speed):
        self.origin, self.goal = origin.copy(), goal.copy()
        self.segment_offset = self.offset.copy()
        travel = float(np.max(np.abs(goal - origin)))
        self.duration = max(5., 1.5 * travel / max_speed)
        if travel > 0. and 1.5 * travel / self.duration > .8 + 1e-9:
            self.stop('reference path rate bound exceeded')
            raise ValueError(self.reason)
        self.preflight_index = 0
        self.quiet_since = None
        self.stall_since = None

    def begin(self, *args, **kwargs):
        explicit_goal = kwargs.get('goal')
        self.returning = explicit_goal is not None
        if not self.returning:
            kwargs = dict(kwargs, goal=WORK_HOVER)
        super().begin(*args, **kwargs)
        self.final_goal = self.goal.copy()
        self.torque_since = None
        self.unloaded_reference = None
        if self.returning:
            self.segment = 'return_stowed'
            self._segment(self.origin, self.final_goal, self.RETRACT_MAX_SPEED)
        else:
            self.segment = 'to_work'
            self._segment(self.origin, self.final_goal, self.UNFOLD_MAX_SPEED)

    def _unload_to_measured(self, q, bounds, clearance):
        safe_q = np.clip(q, bounds[:, 0], bounds[:, 1])
        if clearance(safe_q):
            self.reference = safe_q.copy()
            self.unloaded_reference = safe_q.copy()

    def _arrival_tolerance(self):
        return .15 if self.segment == 'to_work' else .12

    def tick(self, now, q, qd, *, feedback_time, standing, clearance,
             visual=None, stop=False, tau=None):
        if stop:
            self.stop()
        if self.phase == 'held':
            return self.reference.copy()
        try:
            q, qd = self._vector(q), self._vector(qd)
            if (not np.isfinite([now, feedback_time]).all()
                    or not 0 < now - self.last <= .100001
                    or not 0 <= now - feedback_time <= .1):
                raise ValueError('reference preparation feedback/control timing interrupted')
            bounds = getattr(self, 'entry_bounds', self.tool.limits)
            if np.any(q < bounds[:, 0] - .01) or np.any(q > bounds[:, 1] + .01):
                raise ValueError('measured reference arm outside captured envelope')
            if not standing or max(abs(qd)) > 1.8:
                raise ValueError('unstable base or arm overspeed')
            if not clearance(q):
                raise ValueError('measured tool clearance rejected')
            if tau is not None:
                tau_vec = self._vector(tau)
                if bool(np.any(np.abs(tau_vec) > self.TORQUE_GUARD_NM)):
                    self.torque_since = now if self.torque_since is None else self.torque_since
                    if now - self.torque_since >= self.TORQUE_HOLD_S:
                        self._unload_to_measured(q, bounds, clearance)
                        raise ValueError('reference arm sustained high torque; unloaded to measured pose')
                else:
                    self.torque_since = None
            u = float(np.clip((now - self.started) / self.duration, 0., 1.))
            candidate = self.curve(u)
            self._bounded(candidate)
            if not clearance(candidate):
                raise ValueError('proposed tool clearance rejected')
            tol = self._arrival_tolerance()
            err = float(np.max(np.abs(q - candidate)))
            if self.phase == 'raising':
                arrived = u >= 1. and float(np.max(np.abs(q - self.goal))) < tol
                quiet = arrived and float(np.max(np.abs(qd))) < .12
                self.quiet_since = (now if self.quiet_since is None else self.quiet_since) if quiet else None
                done = self.quiet_since is not None and now - self.quiet_since >= .3
                if done:
                    self.stall_since = None
                    self.phase = 'await_visual'
                else:
                    blocked = ((err >= tol if u >= 1. else err > max(tol, self.STALL_ERROR_RAD))
                               and float(np.max(np.abs(qd))) < self.STALL_SPEED_RAD_S)
                    self.stall_since = (now if self.stall_since is None else self.stall_since) if blocked else None
                    if self.stall_since is not None and now - self.stall_since >= self.STALL_HOLD_S:
                        self._unload_to_measured(q, bounds, clearance)
                        raise ValueError('reference arm stalled against obstacle or ground; unloaded to measured pose')
                    if now - self.started > self.duration + 12.:
                        self._unload_to_measured(q, bounds, clearance)
                        raise ValueError('reference preparation arrival timeout')
            elif self.phase in ('await_visual', 'ready') and not self.returning:
                # Hold calibrated WORK_HOVER safely while waiting for 5 distinct
                # fresh paired vision frames; never plunge downward with uncalibrated URDF IK.
                valid = visual is not None and visual.get('valid') is True
                if valid:
                    stamp = float(visual['capture_time'])
                    valid = np.isfinite(stamp) and 0. <= now - stamp <= VISION_MAX_CAPTURE_AGE_S
                if not valid:
                    self.accepted = 0
                    self.phase = 'await_visual'
                else:
                    seq = int(visual['sequence'])
                    if self.sequence is not None and seq < self.sequence:
                        raise ValueError('rear sequence went backwards')
                    if float(np.max(np.abs(qd))) >= .12:
                        self.accepted = 0
                    elif visual.get('measurement_valid', True) and (self.sequence is None or seq > self.sequence):
                        self.accepted += 1
                    self.sequence = seq
                    self.phase = 'ready' if self.accepted >= 3 else 'await_visual'
            self.reference = candidate
            self.velocity[:] = 0.
            self.last = now
            return candidate.copy()
        except Exception as exc:
            self.stop(str(exc))
            raise

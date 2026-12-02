"""Offline SDK preparation coordinator; deliberately not wired to robot IO.

Assumption: manufacturer terminal point load 2.93 kg. No custom feedforward,
policy handover, visual lowering, or automatic PASSIVE fallback.
"""
from sdk_joint_gate import JointTrackingGate

TERMINAL_LOAD_KG = 2.93


class SDKPreparation:
    def __init__(self, preparation):
        self.gate = JointTrackingGate()
        self.preparation = preparation
        self.phase = 'idle'

    def begin(self, now, q, *, feedback_time, mode, fault=False):
        result = self.gate.begin(now, q, feedback_time=feedback_time, mode=mode, fault=fault)
        self.phase = 'handshake'
        return result

    def tick(self, now, q, qd, *, feedback_time, mode, standing,
             clearance, prepare=False, stop=False, fault=False):
        result = self.gate.tick(now, feedback_time=feedback_time, mode=mode,
                                stop=stop, fault=fault)
        if self.gate.phase in ('blocked', 'stopped'):
            self.preparation.stop(self.gate.reason)
            self.phase = self.gate.phase
            return result
        if not result['allow_trajectory']:
            return result
        try:
            if self.phase == 'handshake':
                self.phase = 'standing_wait'
            if prepare and self.phase == 'standing_wait':
                self.preparation.begin(now, q, qd, feedback_time=feedback_time,
                                       standing=standing, clearance=clearance)
                self.phase = 'raising'
                # begin and tick must not share the same trajectory timestamp.
                target = self.preparation.reference
            elif self.phase == 'raising':
                target = self.preparation.tick(now, q, qd, feedback_time=feedback_time,
                                              standing=standing, clearance=clearance)
                if self.preparation.phase == 'await_visual':
                    self.phase = 'staging_hold'
            else:
                target = self.gate.reference
                if not clearance(q) or not clearance(target):
                    raise ValueError('hold clearance rejected')
                measured = self.gate.angles(q)
                if max(abs(a-b) for a,b in zip(measured,target)) > .15:
                    raise ValueError('hold following error exceeds 0.15 rad')
            self.gate.accept_checked_reference(target)
            result['q'] = self.gate.reference
            return result
        except Exception as exc:
            self.preparation.stop(str(exc))
            self.gate.phase, self.gate.reason = 'blocked', str(exc)
            self.phase = 'blocked'
            # Do not label a following/geometry failure as a healthy hold.
            return dict(request=None, track=False, allow_trajectory=False, reason=str(exc))

"""Offline candidate for nonblocking SDK ownership handshaking.

No SDK, transport or motor writes. Not yet connected to the hardware runner.
Do not treat a software hold result as proof that an actuator is holding.
"""
import math


class JointTrackingGate:
    def __init__(self):
        self.phase = 'idle'
        self.reason = ''
        self.reference = None
        self.started = self.last = None

    @staticmethod
    def angles(q):
        q = tuple(float(v) for v in q)
        if len(q) != 6 or not all(math.isfinite(v) for v in q):
            raise ValueError('six finite measured joint angles required')
        return q

    def begin(self, now, q, *, feedback_time, mode, fault=False):
        if self.phase != 'idle':
            raise ValueError('no automatic restart')
        if fault or mode != 'PASSIVE':
            raise ValueError('requires independently supported PASSIVE start')
        if not all(map(math.isfinite, (now, feedback_time))) or not 0 <= now-feedback_time < .1:
            raise ValueError('fresh measured start required')
        self.reference = self.angles(q)
        self.started = self.last = now
        self.phase = 'awaiting_mode'
        return dict(request='JOINTCTRL', track=False, q=self.reference)

    def tick(self, now, *, feedback_time, mode, fault=False, stop=False):
        if self.phase == 'idle':
            raise ValueError('begin required')
        if self.phase == 'blocked':
            return dict(request=None, track=False, allow_trajectory=False, reason=self.reason)
        fresh = (all(map(math.isfinite, (now, feedback_time))) and
                 0 <= now-feedback_time < .1 and 0 <= now-self.last <= .04)
        if fault or not fresh or (self.phase in ('ready', 'stopped') and mode != 'JOINTCTRL'):
            self.phase, self.reason = 'blocked', 'fault, stale feedback, or lost controller mode'
        elif self.phase == 'awaiting_mode' and now-self.started >= .5:
            self.phase, self.reason = 'blocked', 'JOINTCTRL acknowledgement timeout'
        elif stop:
            self.phase, self.reason = 'stopped', 'operator stop; trajectory disabled'
        elif self.phase == 'awaiting_mode' and mode == 'JOINTCTRL':
            self.phase = 'ready'
        self.last = now
        # No PASSIVE/LOWCMD fallback: physical fault handling belongs to the
        # independently checked native owner, not this candidate gate.
        return dict(request=None, track=self.phase in ('ready', 'stopped') and mode == 'JOINTCTRL',
                    q=self.reference, allow_trajectory=self.phase == 'ready', reason=self.reason)

    def accept_checked_reference(self, q):
        """Caller must validate limits, clearance and trajectory before this.

        Remember the last submitted reference so stop never jumps back to the
        acquisition pose. This does not send or acknowledge a motor command.
        """
        if self.phase != 'ready':
            raise ValueError('joint tracking not ready')
        self.reference = self.angles(q)

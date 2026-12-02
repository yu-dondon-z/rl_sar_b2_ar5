"""Decision shared by the real foreground loop and offline boundary tests."""
import numpy as np


class AcquisitionSettle:
    """Hold captured targets; require 0.3 s quiet after mode acknowledgement."""
    def __init__(self, now, require_prone=True, expected_mode=2, minimum_hold_s=0.):
        self.expected_mode=expected_mode
        self.minimum_hold_s=minimum_hold_s
        self.require_prone = require_prone
        self.started = self.last = now
        self.quiet_since = None

    def update(self, now, sensor, key=None):
        if key == '9':
            raise ValueError('operator cancelled SDK settling')
        if not 0 <= now-self.last <= .040001:
            raise ValueError('SDK settling control timing interrupted')
        self.last = now
        if (not feedback_jointctrl_ready(sensor, now, self.expected_mode) or
                not 0 <= now-sensor['b2_receipt'] < .1 or
                not sensor.get('motor_health_ready') or sensor.get('b2_flags',1)&1):
            raise ValueError('SDK settling lost healthy feedback or controller mode')
        if now-self.started >= self.minimum_hold_s+2.:
            raise ValueError('SDK settling did not become stationary within 2 s')
        q, qd = np.asarray(sensor['q']), np.asarray(sensor['qd'])
        if not np.isfinite(np.r_[q,qd]).all() or (self.require_prone and not np.all(q[9:13] < -2.)):
            raise ValueError('SDK settling requires finite prone feedback')
        quiet = np.max(np.abs(qd)) < .2
        self.quiet_since = (now if self.quiet_since is None else self.quiet_since) if quiet else None
        return (now-self.started>=self.minimum_hold_s and self.quiet_since is not None and now-self.quiet_since >= .3)

def feedback_jointctrl_ready(sensor, now, expected_mode=2):
    """Trust only a fresh controller-state reply with clean joint status."""
    if sensor.get('z1_mode') != expected_mode or sensor.get('fault') or sensor.get('arm_fault'):
        return False
    if not 0 <= now-sensor.get('z1_receipt',float('inf')) < .1:
        return False
    if any(int(v) & 0x3f for v in sensor.get('z1_error',())):
        return False
    if any(int(v) for v in sensor.get('z1_connected',())):
        return False
    return True


def confirmed(now, started, native_ready, key, timeout=.5):
    if key == '9':
        raise ValueError('operator cancelled SDK acquisition; no stand trajectory started')
    if native_ready not in (0, 1) or not 0 <= now-started < timeout:
        raise ValueError('JOINTCTRL acquisition failed or timed out')
    return native_ready == 1

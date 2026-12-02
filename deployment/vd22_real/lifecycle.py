"""VD22 operator/actor arbiter. No transport, posture generator or motor writer."""
from enum import Enum


class Phase(str, Enum):
    PRONE = 'prone'
    RISING = 'rising'
    STANDING = 'standing'
    ALIGNING = 'aligning'
    READY = 'ready'
    TRACKING = 'tracking'
    BRAKING = 'braking'
    STOWING = 'stowing'
    LOWERING = 'lowering'
    FAULT = 'fault'


class Supervisor:
    """A fresh instance requires independent confirmation of the initial posture."""
    def __init__(self):
        self.phase = None

    def confirm_prone(self):
        if self.phase is not None:
            raise ValueError('cannot rearm an active or faulted session')
        self.phase = Phase.PRONE

    def step(self, *, key=None, feedback_ok=False, clearance_ok=False,
             vision_ok=False, arrived=False, emergency=False):
        p = self.phase
        if p is None:
            raise ValueError('initial posture not confirmed')
        if p == Phase.FAULT or emergency or not feedback_ok or not clearance_ok:
            self.phase = Phase.FAULT
        elif key == '9' or (p == Phase.TRACKING and not vision_ok):
            # Stop has priority over arrival or a new frame. Only a controlled
            # stop from a known posture may continue into automatic stowing.
            if p == Phase.TRACKING:
                self.phase = Phase.BRAKING
            elif p in (Phase.STANDING, Phase.READY):
                self.phase = Phase.STOWING
            elif p in (Phase.RISING, Phase.ALIGNING):
                self.phase = Phase.FAULT
        elif key is not None:
            if (key, p) == ('0', Phase.PRONE):
                self.phase = Phase.RISING
            elif (key, p) == ('1', Phase.STANDING):
                self.phase = Phase.ALIGNING
            elif (key, p) == ('2', Phase.READY) and vision_ok:
                self.phase = Phase.TRACKING
        elif arrived:
            self.phase = {Phase.RISING: Phase.STANDING,
                          Phase.ALIGNING: Phase.READY if vision_ok else Phase.ALIGNING,
                          Phase.BRAKING: Phase.STOWING,
                          Phase.STOWING: Phase.LOWERING,
                          Phase.LOWERING: Phase.PRONE}.get(p, p)
        return self.phase

    @property
    def allow_tracking_actor(self):
        return self.phase == Phase.TRACKING

    def dispatch(self, observation, infer, sink):
        """For tracking targets only. No cached target is returned on inhibition."""
        if not self.allow_tracking_actor:
            return False
        try:
            _, target = infer(observation)
            sink(target)
        except Exception:
            self.phase = Phase.FAULT
            raise
        return True

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'deployment/vd22_real'))
from sdk_joint_gate import JointTrackingGate


class JointGateTests(unittest.TestCase):
    def begin(self):
        gate = JointTrackingGate()
        result = gate.begin(0., [0., .1, -.1, 0., 0., 0.], feedback_time=0., mode='PASSIVE')
        self.assertFalse(result['track'])
        return gate

    def test_ack_then_stop_never_resumes(self):
        gate = self.begin()
        self.assertFalse(gate.tick(.01, feedback_time=.01, mode='PASSIVE')['allow_trajectory'])
        self.assertTrue(gate.tick(.02, feedback_time=.02, mode='JOINTCTRL')['allow_trajectory'])
        self.assertFalse(gate.tick(.03, feedback_time=.03, mode='JOINTCTRL', stop=True)['allow_trajectory'])
        self.assertFalse(gate.tick(.04, feedback_time=.04, mode='JOINTCTRL')['allow_trajectory'])

    def test_timeout_no_passive_fallback(self):
        gate = self.begin()
        for i in range(1, 52):
            result = gate.tick(i*.01, feedback_time=i*.01, mode='PASSIVE')
        self.assertEqual(gate.phase, 'blocked')
        self.assertIsNone(result['request'])

    def test_fault_latches_and_disables_tracking(self):
        gate = self.begin()
        gate.tick(.01, feedback_time=.01, mode='JOINTCTRL')
        self.assertFalse(gate.tick(.02, feedback_time=.02, mode='JOINTCTRL', fault=True)['track'])
        self.assertFalse(gate.tick(.03, feedback_time=.03, mode='JOINTCTRL')['allow_trajectory'])
        with self.assertRaises(ValueError):
            gate.begin(.04, [0]*6, feedback_time=.04, mode='PASSIVE')

    def test_stale_and_loss_of_mode(self):
        for mode, feedback in [('PASSIVE', .02), ('JOINTCTRL', -.2)]:
            gate = self.begin()
            gate.tick(.01, feedback_time=.01, mode='JOINTCTRL')
            self.assertFalse(gate.tick(.02, feedback_time=feedback, mode=mode)['track'])


if __name__ == '__main__':
    unittest.main()

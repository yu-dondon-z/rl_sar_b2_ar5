import unittest

import numpy as np

from vd22_lifecycle import LoadedStandSession, legacy


class LoadedReturnTest(unittest.TestCase):
    def setup_stop(self):
        # Recorded RR hip values (rounded angles) at the failed stop.
        session = LoadedStandSession()
        q = session.target.copy()
        rr = legacy.JOINTS.index('RR_hip_joint')
        servo = q.copy()
        servo[rr] = .014
        q[rr] = servo[rr] - 70.3253 / legacy.STAND_KP[rr]
        session.move('return_stand', 0., servo, 'test')
        session.arrival_legs = q[legacy.LEGS].copy()
        q[rr] = -.138
        return session, q, rr

    def test_load_bias_is_not_pose_error(self):
        s, q, rr = self.setup_stop()
        self.assertGreater(legacy.Session.preparation_status(s, 8., q)['max_error_rad'], .15)
        self.assertLess(s.preparation_status(8., q)['max_error_rad'], .005)
        s.advance(8., q, np.zeros(18), np.zeros(3), [0, 0, -1])
        self.assertEqual(s.mode, 'ready')
        self.assertAlmostEqual(s.target[rr], .014)

    def test_drift_is_rejected_even_if_servo_target_reached(self):
        s, q, rr = self.setup_stop()
        q[rr] = s.end[rr]
        s.advance(8., q, np.zeros(18), np.zeros(3), [0, 0, -1])
        self.assertEqual(s.mode, 'held')

    def test_invalid_encoder_is_not_an_arrival(self):
        s, q, rr = self.setup_stop()
        q[rr] = np.nan
        with self.assertRaises(RuntimeError):
            s.preparation_status(8., q)

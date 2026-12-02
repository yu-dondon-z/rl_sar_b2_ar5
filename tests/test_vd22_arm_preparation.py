"""Reference logic tests with an explicit synthetic tool, not hardware acceptance."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
               str(Path(__file__).resolve().parents[1]/'deployment/vd22_real')]
from arm_preparation import ArmPreparation, ReferencePreparation, STAGING, WORK_HOVER, V12_UNFOLDED


class Tool:
    limits = np.array([[-3.,3.], [0.,3.], [-3.,0.], [-3.,3.], [-3.,3.], [-3.,3.]])

    def align_reference(self, q, qd, ref, pose, plane):
        return ref.copy()

    def pose(self, q):
        return np.zeros(3), np.eye(3)


class PreparationTests(unittest.TestCase):
    def test_reference_immediate_progress_and_work_hover_arrival(self):
        c=ReferencePreparation(Tool());start=np.array([0,.3,-.3,0,0,0.])
        c.begin(0.,start,np.zeros(6),feedback_time=0.,standing=True,clearance=lambda _:True)
        self.assertEqual(c.segment,'to_work')
        self.assertAlmostEqual(c.duration,5.,places=5)
        q=c.tick(.02,start,np.zeros(6),feedback_time=.02,standing=True,clearance=lambda _:True)
        self.assertGreater(np.max(abs(q-start)),0.)
        t=.02
        while c.phase=='raising':
            t=round(t+.02,8)
            measured=c.reference.copy()+np.array([0.,.10,0.,0.,0.,0.])
            c.tick(t,measured,np.zeros(6),feedback_time=t,standing=True,clearance=lambda _:True)
            self.assertLess(t,7.)
        self.assertEqual(c.phase,'await_visual')
        np.testing.assert_allclose(c.reference,WORK_HOVER)

    def test_reference_keeps_next_target_collision_guard(self):
        c=ReferencePreparation(Tool());start=np.array([0,.3,-.3,0,0,0.])
        c.begin(0.,start,np.zeros(6),feedback_time=0.,standing=True,clearance=lambda _:True)
        with self.assertRaisesRegex(ValueError,'proposed tool clearance'):
            c.tick(.02,start,np.zeros(6),feedback_time=.02,standing=True,
                   clearance=lambda q:np.array_equal(q,start))
        self.assertEqual(c.phase,'held')

    def test_reference_direct_5s_work_hover_and_direct_retract(self):
        c=ReferencePreparation(Tool());start=np.array([0,.3,-.3,0,0,0.])
        c.begin(0.,start,np.zeros(6),feedback_time=0.,standing=True,clearance=lambda _:True)
        for u in np.linspace(0,1,101):
            expected=start+(WORK_HOVER-start)*u*u*(3-2*u)
            np.testing.assert_allclose(c.curve(u),expected)
        t=0.
        while c.phase=='raising':
            t=round(t+.02,8);q=c.reference.copy()
            c.tick(t,q,np.zeros(6),feedback_time=t,standing=True,clearance=lambda _:True)
            np.testing.assert_array_equal(c.velocity,np.zeros(6))
            self.assertLess(t,7.)
        np.testing.assert_allclose(c.reference,WORK_HOVER)
        # Retract from drooped WORK_HOVER returns directly in ~5 s without stalling on half-gain droop.
        drooped=WORK_HOVER+np.array([0.,.11,.03,.01,0.,0.])
        r=ReferencePreparation(Tool())
        r.begin(0.,drooped,np.zeros(6),feedback_time=0.,standing=True,clearance=lambda _:True,goal=start)
        self.assertEqual(r.segment,'return_stowed')
        self.assertLessEqual(r.duration,5.5)
        t=0.
        while r.phase=='raising':
            t=round(t+.02,8)
            q=r.reference.copy()+np.array([0.,.08,0.,0.,0.,0.])
            r.tick(t,q,np.zeros(6),feedback_time=t,standing=True,clearance=lambda _:True)
            self.assertLess(t,7.)
        np.testing.assert_allclose(r.reference,start)

    def test_reference_stalled_feedback_unloads_before_overheat(self):
        c=ReferencePreparation(Tool());q=np.array([0,.3,-.3,0,0,0.])
        c.begin(0.,q,np.zeros(6),feedback_time=0.,standing=True,clearance=lambda _:True)
        with self.assertRaisesRegex(ValueError,'stalled against obstacle or ground'):
            for k in range(1,500):
                t=round(k*.02,8);c.tick(t,q,np.zeros(6),feedback_time=t,standing=True,clearance=lambda _:True)
                self.assertFalse(c.ready)
        self.assertEqual(c.phase,'held')
        self.assertLess(t,8.)
        np.testing.assert_allclose(c.unloaded_reference,q)
        np.testing.assert_allclose(c.reference,q)

    def test_reference_sustained_high_torque_unloads_to_measured(self):
        c=ReferencePreparation(Tool());start=WORK_HOVER.copy()
        c.begin(0.,start,np.zeros(6),feedback_time=0.,standing=True,clearance=lambda _:True,goal=np.zeros(6))
        jammed=start.copy()
        with self.assertRaisesRegex(ValueError,'sustained high torque'):
            for k in range(1,200):
                t=round(k*.02,8)
                c.tick(t,jammed,np.zeros(6),feedback_time=t,standing=True,
                       clearance=lambda _:True,tau=np.array([0.,51.5,0.,0.,0.,0.]))
        self.assertEqual(c.phase,'held')
        self.assertLess(t,2.0)
        np.testing.assert_allclose(c.unloaded_reference,jammed)

    def test_stuck_arm_slows_then_latches_without_running_to_goal(self):
        c=self.start();actual=c.reference.copy();last_v=np.zeros(6)
        with self.assertRaisesRegex(ValueError,'cannot follow slowed'):
            for k in range(1,3001):
                t=k*.02
                c.tick(t,actual,np.zeros(6),feedback_time=t,standing=True,clearance=lambda _:True)
                self.assertLess(np.max(np.abs(c.reference-actual)),.12)
                self.assertLessEqual(np.max(np.abs(c.velocity-last_v))/.02,.1001)
                last_v=c.velocity.copy()
        self.assertEqual(c.phase,'held')
        np.testing.assert_array_equal(c.velocity,np.zeros(6))

    def test_recovered_tracking_resumes_smoothly_before_fault(self):
        c=self.start();last_v=np.zeros(6);min_rate=1.
        for k in range(1,1501):
            t=k*.02;q=c.reference.copy()
            if 6.<t<6.6:q[2]+=.035
            c.tick(t,q,np.zeros(6),feedback_time=t,standing=True,clearance=lambda _:True)
            self.assertLessEqual(np.max(np.abs(c.velocity-last_v))/.02,.1001)
            last_v=c.velocity.copy()
            if 6.<t<6.6:min_rate=min(min_rate,c.progress_rate)
        self.assertLess(min_rate,.8)
        self.assertEqual(c.phase,'await_visual')

    def start(self, q=None):
        controller = ArmPreparation(Tool())
        q = np.array([0., .3, -.3, 0., 0., 0.]) if q is None else q
        controller.begin(0., q, np.zeros(6), feedback_time=0., standing=True,
                         clearance=lambda _: True)
        return controller

    def step(self, c, now, **kwargs):
        return c.tick(now, c.reference.copy(), np.zeros(6), feedback_time=now,
                      standing=True, clearance=lambda _: True, **kwargs)

    def staged(self):
        c = self.start()
        now = 0.
        while c.phase == 'raising':
            now = round(now+.02, 8)
            self.step(c, now)
            self.assertLess(now, 40)
        return c, now

    def test_limits_reject_recorded_negative_second_axis(self):
        with self.assertRaisesRegex(ValueError, 'no startup clipping'):
            self.start(np.array([0., -.09953, 0., -.23, 0., 0.]))

    def test_trajectory_bounds_and_no_early_ready(self):
        c = self.start()
        previous = c.reference.copy()
        velocity = np.zeros(6)
        for k in range(1, int(np.ceil((2.02+c.duration+2.)/.02))+1):
            q = self.step(c, k*.02)
            v = (q-previous)/.02
            self.assertLessEqual(max(abs(v)), .080001)
            self.assertLessEqual(max(abs(v-velocity))/.02, .100001)
            previous, velocity = q, v
        np.testing.assert_allclose(c.reference, STAGING)
        self.assertEqual(c.phase, 'await_visual')
        self.assertFalse(c.ready)

    def test_stop_latches_reference(self):
        c = self.start()
        self.step(c, .02)
        before = c.reference.copy()
        self.step(c, .04, stop=True)
        np.testing.assert_array_equal(self.step(c, .06), before)
        self.assertEqual(c.phase, 'held')
        with self.assertRaises(ValueError):
            c.begin(.08, before, np.zeros(6), feedback_time=.08,
                    standing=True, clearance=lambda _: True)

    def test_timing_error_holds_last_reference(self):
        c = self.start()
        before = c.reference.copy()
        with self.assertRaisesRegex(ValueError, 'timing'):
            self.step(c, .1)
        self.assertEqual(c.phase, 'held')
        np.testing.assert_array_equal(c.reference, before)

    def test_five_distinct_frames_and_loss(self):
        c, now = self.staged()
        def packet(seq, stamp):
            return dict(valid=True, directly_observed=True, sequence=seq, startup_blend=1.,
                        capture_time=stamp, tool_pose_b=[0,0,0,1,0,0,0],
                        ground_plane_b=[0,0,1,0])
        for _ in range(6):
            now += .02
            self.step(c, now, visual=packet(1, now))
        self.assertEqual(c.accepted, 1)
        self.assertFalse(c.ready)
        for seq in range(2, 6):
            now += .02
            self.step(c, now, visual=packet(seq, now))
        self.assertTrue(c.ready)
        with self.assertRaisesRegex(ValueError, 'lost or stale'):
            self.step(c, now+.02, visual=packet(6, now-1))
        self.assertEqual(c.phase, 'held')

    def test_clearance_rejects_proposed_step(self):
        c = self.start()
        old = c.reference.copy()
        for i in range(101):
            now=(i+1)*.02
            c.tick(now,old,np.zeros(6),feedback_time=now,standing=True,clearance=lambda q:True)
            np.testing.assert_array_equal(c.reference,old)
        now+=.02
        with self.assertRaisesRegex(ValueError, 'proposed'):
            c.tick(now, old, np.zeros(6), feedback_time=now, standing=True,
                   clearance=lambda q: np.array_equal(q, old))
        np.testing.assert_array_equal(c.reference, old)
        self.assertEqual(c.phase, 'held')


if __name__ == '__main__':
    unittest.main()

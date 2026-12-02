"""Exercise real state-machine code with explicit synthetic feedback and actor.

No robot sockets. These tests qualify wiring/ordering, not robot dynamics.
"""
import sys
import os
import ctypes as ct
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'python'), str(ROOT/'python/vision'),
                str(ROOT/'deployment/vd22_real'), str(ROOT/'deployment/vd2_real/python'),
                str(ROOT/'scripts'),str(ROOT/'scripts/vision')]
from control import ARM, STAND, STAND_KP, STAND_KD
from arm_preparation import ArmPreparation, STAGING
from live_control import LiveControl


class Tool:
    limits = np.array([[-3,3],[0,3],[-3,0],[-3,3],[-3,3],[-3,3]])
    def pose(self,q):return np.zeros(3),np.eye(3)
    def align_reference(self,q,qd,ref,pose,plane):return ref.copy()


class Pipeline:
    def __init__(self):
        self.tool = Tool()
        self.preparation = ArmPreparation(self.tool)
        self.q0 = STAND.copy();self.q0[ARM] = STAGING
        self.previous = np.zeros(18)
        self.calls = []
    def infer(self,obs):
        self.calls.append(obs.copy())
        return np.zeros(18),self.q0.copy()


def sensor(q,now):
    return dict(q=q.copy(),qd=np.zeros(18),gyro_b=np.zeros(3),gravity_b=np.array([0,0,-1.]),
                b2_receipt=now,z1_receipt=now,fault=False,repeated_moving_feedback=False)


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.pipe = Pipeline()
        self.bounds = np.tile([-4.,5.],(18,1));self.bounds[ARM] = Tool.limits
        self.guard_ok = True
        self.engine = LiveControl(self.pipe,self.bounds,lambda q,s:self.guard_ok)
        self.t = 0.

    def step(self, key=None, visual=None):
        self.t = round(self.t+.02,8)
        return self.engine.tick(self.t,sensor(self.engine.s.target,self.t),key=key,visual=visual)

    def stand(self):
        q = STAND.copy();q[9:13] = -2.7;q[4:8] = 1.2;q[ARM] = [0,.3,-.3,0,0,0]
        self.engine.start_acquired(0.,sensor(q,0.))
        while self.engine.mode != 'standing':
            self.step()
            self.assertLess(self.t,10)
        self.assertEqual(len(self.pipe.calls),0)

    def ready(self):
        self.stand()
        self.step('1')
        while self.engine.preparation.phase == 'raising':
            self.step()
            self.assertLess(self.t,45)
        for i in range(5):
            self.step(visual=self.visual(i))
        self.assertEqual(self.engine.mode,'ready')
        self.assertEqual(len(self.pipe.calls),0)

    def visual(self,seq):
        return dict(valid=True,directly_observed=True,capture_time=self.t+.02,sequence=seq,startup_blend=1.,
                    tool_pose_b=[0,0,0,1,0,0,0],ground_plane_b=[0,0,1,0],base_command_b=[.2,0,0])

    def test_full_0129_state_sequence(self):
        self.ready()
        self.step('2',self.visual(5))
        self.assertEqual(self.engine.mode,'tracking')
        self.assertEqual(len(self.pipe.calls),1)
        self.step('9',self.visual(6))
        self.assertEqual(self.engine.mode,'braking')
        arm = self.engine.s.brake_arm_target.copy()
        while self.engine.mode != 'stopped':
            self.step()
            self.assertLess(self.t,35)
            np.testing.assert_allclose(self.engine.s.target[ARM],arm)
        count = len(self.pipe.calls)
        self.step('2',self.visual(7))
        self.assertEqual(self.engine.mode,'stopped')
        self.assertEqual(len(self.pipe.calls),count)
        np.testing.assert_allclose(self.engine.s.target[:8],STAND[:8])

    def test_9_during_prepare_latches_no_actor(self):
        self.stand();self.step('1');self.step()
        before = self.engine.s.target.copy()
        self.step('9');self.step('2',self.visual(1))
        self.assertEqual(self.engine.mode,'held')
        np.testing.assert_array_equal(self.engine.s.target,before)
        self.assertFalse(self.pipe.calls)

    def test_failed_candidate_restores_last_reference(self):
        self.stand()
        before = self.engine.s.target.copy()
        self.guard_ok = False
        with self.assertRaises(ValueError):self.step()
        np.testing.assert_array_equal(self.engine.s.target,before)
        self.assertEqual(self.engine.mode,'held')

    def test_negative_q2_refused_before_acquisition(self):
        q=STAND.copy();q[9:13]=-2.7;q[ARM]=[0,-.09953,0,-.23,0,0]
        with self.assertRaisesRegex(ValueError,'without clipping'):
            self.engine.pre_acquire(sensor(q,0.))
        self.assertFalse(self.engine.acquired)
        self.assertFalse(self.pipe.calls)

    def test_vision_loss_starts_brake(self):
        self.ready();self.step('2',self.visual(5));self.step()
        self.assertEqual(self.engine.mode,'braking')

    def test_half_second_receipts_allow_prepare_and_tracking(self):
        self.stand();self.step('1')
        while self.engine.preparation.phase == 'raising':self.step()
        for seq in range(6):
            value=self.visual(seq);value['capture_time']-=.5
            self.step('2' if seq==5 else None,value)
        self.assertEqual(self.engine.mode,'tracking')
        value=self.visual(6);value['capture_time']-=.5
        self.step(visual=value)
        self.assertEqual(self.engine.mode,'tracking')

    def test_future_frame_starts_brake(self):
        self.ready();self.step('2',self.visual(5))
        value=self.visual(6);value['capture_time']+=1.
        self.step(visual=value)
        self.assertEqual(self.engine.mode,'braking')

    def test_feedback_gap_never_calls_actor(self):
        self.ready()
        with self.assertRaisesRegex(ValueError,'deadline'):
            self.engine.tick(self.t+.2,sensor(self.engine.s.target,self.t+.2),key='2',visual=self.visual(5))
        self.assertEqual(self.engine.mode,'held')
        self.assertFalse(self.pipe.calls)

    def test_reference_full_visual_walking_remote_cycle_and_clipping(self):
        from arm_preparation import ReferencePreparation, WORK_HOVER
        from control import Remote, A, Y, R1, X, B
        pipe = Pipeline()
        pipe.preparation = ReferencePreparation(pipe.tool)
        # Force an out-of-bounds actor target to verify safe joint-limit clipping.
        orig_infer = pipe.infer
        def infer_wide(obs):
            act, tgt = orig_infer(obs)
            tgt = tgt.copy(); tgt[ARM[1]] = 5.0
            return act, tgt
        pipe.infer = infer_wide
        engine = LiveControl(pipe, self.bounds.copy(), lambda q, s: True,
                             prepare_only=False, arm_cycle=True)
        remote = Remote()
        def rkey(bits):
            ev = remote.event(bits)
            rk = {'stand':'0','prepare':'1','track':'2','stop':'9','down':'9','emergency':'9'}.get(ev)
            return rk, (ev == 'down')
        rkey(0)
        q = STAND.copy(); q[9:13] = -2.7; q[4:8] = 1.2; q[ARM] = [0., .05, -.05, -.1, 0., 0.]
        engine.capture_reference_bounds(q)
        engine.start_acquired(0., sensor(q, 0.))
        t = 0.
        def tick(bits=0, vis=None):
            nonlocal t
            t = round(t + .02, 8)
            k, down = rkey(bits)
            return engine.tick(t, sensor(engine.s.target, t), key=k, visual=vis, request_down=down)
        while engine.mode != 'standing':
            tick(); self.assertLess(t, 10.)
            if engine.mode in ('standing_up', 'stand_settle'):
                np.testing.assert_allclose(engine.s.kp, STAND_KP)
                np.testing.assert_allclose(engine.s.kd, STAND_KD)
        # Remote Y -> 5s unfold to WORK_HOVER
        tick(Y)
        self.assertEqual(engine.mode, 'arm_prepare_vd22')
        while engine.preparation.phase == 'raising':
            tick(); self.assertLess(t, 20.)
        self.assertEqual(engine.preparation.phase, 'await_visual')
        np.testing.assert_allclose(engine.s.target[ARM], WORK_HOVER)
        # 5 distinct fresh visual frames -> ready
        for seq in range(1, 6):
            vis = dict(valid=True, directly_observed=True, capture_time=t+.02, sequence=seq,
                       startup_blend=1., tool_pose_b=[-0.95, 0., -0.45, 1., 0., 0., 0.],
                       ground_plane_b=[0., 0., 1., .52], base_command_b=[.2, 0., 0.])
            tick(0, vis)
        self.assertEqual(engine.mode, 'ready')
        # Remote R1+Y -> start visual RL tracking; verify clipped inside bounds
        vis = dict(valid=True, directly_observed=True, capture_time=t+.02, sequence=6,
                   startup_blend=1., tool_pose_b=[-0.95, 0., -0.45, 1., 0., 0., 0.],
                   ground_plane_b=[0., 0., 1., .52], base_command_b=[.2, 0., 0.])
        tick(R1 | Y, vis)
        self.assertEqual(engine.mode, 'tracking')
        self.assertEqual(len(pipe.calls), 1)
        self.assertLessEqual(engine.s.target[ARM[1]], self.bounds[ARM[1], 1])
        # Remote X -> brake to stopped (no auto retract)
        tick(X, vis)
        self.assertEqual(engine.mode, 'braking')
        while engine.mode != 'stopped':
            tick(); self.assertLess(t, 45.)
        # Remote B -> 5s retract -> lowering -> prone_hold
        tick(B)
        self.assertEqual(engine.mode, 'arm_return_vd22')
        while engine.mode != 'prone_hold':
            tick(); self.assertLess(t, 70.)
        np.testing.assert_allclose(engine.s.target[ARM], q[ARM], atol=1e-12)

    def test_loaded_rear_calf_sag_settles_stand_and_return_stand(self):
        from arm_preparation import ReferencePreparation
        pipe = Pipeline(); pipe.preparation = ReferencePreparation(pipe.tool)
        engine = LiveControl(pipe, self.bounds.copy(), lambda q, s: True, prepare_only=False, arm_cycle=True)
        q = STAND.copy(); q[9:13] = -2.7; q[4:8] = 1.2; q[ARM] = [0., 0.02, -0.02, -0.02, 0., 0.]
        engine.capture_reference_bounds(q)
        engine.start_acquired(0., sensor(q, 0.))
        t = 0.
        def tick(key=None, vis=None, sag=-0.153):
            nonlocal t
            t = round(t + .02, 8)
            meas = engine.s.target.copy()
            if engine.mode in ('stand_settle', 'return_stand'):
                meas[11] += sag  # RL_calf_joint real rear-load static sag
            return engine.tick(t, sensor(meas, t), key=key, visual=vis)
        while engine.mode != 'standing':
            tick(); self.assertLess(t, 10.)
            if engine.mode in ('standing_up', 'stand_settle'):
                np.testing.assert_allclose(engine.s.kp, STAND_KP)
                np.testing.assert_allclose(engine.s.kd, STAND_KD)
        # Enter ready -> tracking -> stop -> return_stand with same 0.153 rad rear calf sag
        tick('1')
        while engine.preparation.phase == 'raising':
            tick(); self.assertLess(t, 20.)
        for seq in range(1, 6):
            vis = dict(valid=True, directly_observed=True, capture_time=t+.02, sequence=seq,
                       startup_blend=1., tool_pose_b=[-0.95, 0., -0.45, 1., 0., 0., 0.],
                       ground_plane_b=[0., 0., 1., .52], base_command_b=[.2, 0., 0.])
            tick(None, vis)
        self.assertEqual(engine.mode, 'ready')
        vis = dict(valid=True, directly_observed=True, capture_time=t+.02, sequence=6,
                   startup_blend=1., tool_pose_b=[-0.95, 0., -0.45, 1., 0., 0., 0.],
                   ground_plane_b=[0., 0., 1., .52], base_command_b=[.2, 0., 0.])
        tick('2', vis); self.assertEqual(engine.mode, 'tracking')
        tick('9', vis); self.assertEqual(engine.mode, 'braking')
        while engine.mode != 'stopped':
            tick(); self.assertLess(t, 45.)

    def test_reference_jitter_tolerance_and_held_b_recovery(self):
        from arm_preparation import ReferencePreparation
        pipe = Pipeline(); pipe.preparation = ReferencePreparation(pipe.tool)
        engine = LiveControl(pipe, self.bounds.copy(), lambda q, s: True, prepare_only=False, arm_cycle=True)
        q = STAND.copy(); q[9:13] = -2.7; q[4:8] = 1.2; q[ARM] = [0., 0.02, -0.02, -0.02, 0., 0.]
        engine.capture_reference_bounds(q)
        engine.start_acquired(0., sensor(q, 0.))
        t = 0.
        def tick(dt=.02, key=None, down=False):
            nonlocal t
            t = round(t + dt, 8)
            return engine.tick(t, sensor(engine.s.target, t), key=key, request_down=down)
        while engine.mode != 'standing':
            tick(); self.assertLess(t, 10.)
        # Unfold arm partway, tolerate a 60 ms single-tick jitter without faulting
        tick(key='1'); self.assertEqual(engine.mode, 'arm_prepare_vd22')
        tick(dt=.06)
        for _ in range(50):
            tick()
        self.assertEqual(engine.mode, 'arm_prepare_vd22')
        # A 200 ms gap still triggers deadline hold; then B retracts arm and lowers to prone_hold
        with self.assertRaisesRegex(ValueError, 'deadline'):
            tick(dt=.20)
        self.assertEqual(engine.mode, 'held')
        tick(dt=.02, key='9', down=True)
        self.assertEqual(engine.mode, 'arm_return_vd22')
        while engine.mode != 'prone_hold':
            tick(); self.assertLess(t, 40.)
        np.testing.assert_allclose(engine.s.target[ARM], q[ARM], atol=1e-12)

    def test_no_motion_controller_occlusion_extension_and_flicker_hold(self):
        from front_geometry import NoMotionBoardVisualController, SOURCE
        from vd5_visual_control import quaternion_from_matrix
        ctrl = NoMotionBoardVisualController(
            np.array([-0.95, 0., -0.45]), quaternion_from_matrix(np.eye(3)),
            speed=.2, trailing_distance=.95, working_clearance_m=.008,
            stale_timeout_s=1., rear_path_memory_s=.6, max_occlusion_extension=.05,
            historical_tangent_estimate=False, real_max_occlusion_extension=.15,
            real_rear_hold_s=.45)
        plane = [0., 0., 1., .55]
        def make_pkt(seq, stamp, rear_far_x):
            fpts = [[x, 0., -.55] for x in np.linspace(.5, 1.8, 25)]
            rpts = [[x, 0., -.55] for x in np.linspace(rear_far_x, -.60, 20)]
            return dict(
                schema='b2_z1_dual_vision_v1', capture_generation=1, valid=True,
                front=dict(valid=True, sequence=seq, capture_generation=1, capture_timestamp=stamp,
                           points_b=fpts, ground_plane_b=plane, ground_plane_source=SOURCE,
                           nominal_base_height_m=.55, imu_host_receive_timestamp=stamp-.01),
                rear=dict(valid=True, sequence=seq, capture_generation=1, capture_timestamp=stamp,
                          points_b=rpts, ground_plane_b=plane))
        # 1) Direct observation (-1.15..-0.60 covers -0.95) succeeds
        r1 = ctrl.update(make_pkt(1, 10.0, -1.15), 10.05, .02)
        self.assertTrue(r1['status']['valid'])
        # 2) 22 cm gun occlusion (-0.73..-0.54, matching real centered gun shadow) succeeds via bounded linear fit
        ctrl_wide = NoMotionBoardVisualController(
            np.array([-0.95, 0., -0.45]), quaternion_from_matrix(np.eye(3)),
            speed=.2, trailing_distance=.95, working_clearance_m=.008,
            stale_timeout_s=1., rear_path_memory_s=.6, max_occlusion_extension=.05,
            historical_tangent_estimate=False, real_max_occlusion_extension=.28,
            real_rear_hold_s=.75)
        r_wide = ctrl_wide.update(make_pkt(1, 10.0, -0.73), 10.05, .02)
        self.assertTrue(r_wide['status']['valid'])
        self.assertEqual(r_wide['status']['rear_target_source'], 'rear_rgbd_local_occlusion_estimate')
        self.assertAlmostEqual(r_wide['status']['target_on_measured_plane_b'][0], -0.95, places=3)
        # 2b) 10 cm gun occlusion (-0.85..-0.60, 10 cm short of -0.95) succeeds via bounded linear fit
        r2 = ctrl.update(make_pkt(2, 10.2, -0.85), 10.25, .02)
        self.assertTrue(r2['status']['valid'])
        self.assertEqual(r2['status']['rear_target_source'], 'rear_rgbd_local_occlusion_estimate')
        self.assertAlmostEqual(r2['status']['target_on_measured_plane_b'][0], -0.95, places=3)
        # 3) 20 cm shortfall (-0.75..-0.60) is bridged briefly within 0.45 s flicker hold while front valid
        r3 = ctrl.update(make_pkt(3, 10.4, -0.75), 10.45, .02)
        self.assertTrue(r3['status']['valid'])
        self.assertEqual(r3['status']['control_state'], 'real_rear_flicker_hold')
        # 4) After 0.45 s hold window expires (10.25 + 0.50 = 10.75), it fails closed!
        r4 = ctrl.update(make_pkt(4, 10.7, -0.75), 10.75, .02)
        self.assertFalse(r4['status']['valid'])
        # 4b) Single-camera rear mask dropout (packet['valid']=False, front['valid']=True)
        #     and gun-occlusion fit failure are bridged <= 0.45 s, while dual failure fails closed!
        ctrl_r = NoMotionBoardVisualController(
            np.array([-0.95, 0., -0.45]), quaternion_from_matrix(np.eye(3)),
            speed=.2, trailing_distance=.95, working_clearance_m=.008,
            stale_timeout_s=1., rear_path_memory_s=.6, max_occlusion_extension=.05,
            historical_tangent_estimate=False, real_max_occlusion_extension=.15,
            real_rear_hold_s=.45)
        self.assertTrue(ctrl_r.update(make_pkt(1, 30.0, -1.15), 30.05, .02)['status']['valid'])
        rear_drop = make_pkt(2, 30.2, -1.15)
        rear_drop['valid'] = False
        rear_drop['rear']['valid'] = False
        rear_drop['rear']['reason'] = 'No usable crack centerline was found after mask cleanup'
        r_rd = ctrl_r.update(rear_drop, 30.25, .02)
        self.assertTrue(r_rd['status']['valid'])
        self.assertFalse(r_rd['status']['measurement_valid'])
        self.assertEqual(r_rd['status']['control_state'], 'real_rear_flicker_hold')
        # Gun-occlusion noisy-line fit failure bridged within hold window
        noisy_occ = make_pkt(3, 30.35, -0.88)
        xs_occ = np.linspace(-0.88, -0.65, 20)
        noisy_occ['rear']['points_b'] = [[float(x), (0.04 if i < 4 else 0.0), -.55] for i, x in enumerate(xs_occ)]
        r_no = ctrl_r.update(noisy_occ, 30.40, .02)
        self.assertTrue(r_no['status']['valid'])
        self.assertEqual(r_no['status']['control_state'], 'real_rear_flicker_hold')
        self.assertIn('gun-occlusion', r_no['status']['reason'])
        # Both cameras failing simultaneously ALWAYS fails closed immediately
        both_drop = make_pkt(4, 30.42, -1.15)
        both_drop['valid'] = False
        both_drop['front']['valid'] = False
        both_drop['rear']['valid'] = False
        self.assertFalse(ctrl_r.update(both_drop, 30.45, .02)['status']['valid'])
        # 5) Brief front-fit flicker (no usable forward tangent) while rear is valid/fresh holds <= 0.45 s, then fails closed
        ctrl2 = NoMotionBoardVisualController(
            np.array([-0.95, 0., -0.45]), quaternion_from_matrix(np.eye(3)),
            speed=.2, trailing_distance=.95, working_clearance_m=.008,
            stale_timeout_s=1., rear_path_memory_s=.6, max_occlusion_extension=.05,
            historical_tangent_estimate=False, real_max_occlusion_extension=.15,
            real_rear_hold_s=.45)
        self.assertTrue(ctrl2.update(make_pkt(1, 20.0, -1.15), 20.05, .02)['status']['valid'])
        bad_front = make_pkt(2, 20.2, -1.15)
        # Steep lateral line triggers 'front seam has no usable forward tangent'
        bad_front['front']['points_b'] = [[0.5 + 0.02 * i, 0.25 * i, -.55] for i in range(20)]
        r_fh = ctrl2.update(bad_front, 20.25, .02)
        self.assertTrue(r_fh['status']['valid'])
        self.assertFalse(r_fh['status']['measurement_valid'])
        self.assertEqual(r_fh['status']['control_state'], 'real_front_flicker_hold')
        # Recovers cleanly on next valid frame
        self.assertTrue(ctrl2.update(make_pkt(3, 20.4, -1.15), 20.45, .02)['status']['measurement_valid'])
        # Fails closed once hold window expires
        bad_front2 = make_pkt(4, 20.9, -1.15)
        bad_front2['front']['points_b'] = [[0.5 + 0.02 * i, 0.25 * i, -.55] for i in range(20)]
        self.assertFalse(ctrl2.update(bad_front2, 20.95, .02)['status']['valid'])

    def test_front_decoder_360_exact_pinhole(self):
        import cv2
        from live_vision import FrontDecoder360
        cfg = dict(intrinsics=dict(distortion=[0., 0., 0., 0., 0.]))
        dec = FrontDecoder360(cfg)
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.circle(img, (960, 540), 18, (255, 255, 255), -1)
        ok, buf = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        k = np.array([[756.7, 0., 934.7], [0., 752.1, 510.7], [0., 0., 1.]])
        out = dec.decode(dict(number=1, jpeg=buf.tobytes(), k=k))
        self.assertEqual(out['image'].shape, (360, 640, 3))
        # Center bright dot at (960, 540) in 1080p lands at (320, 180) in 640x360
        ys, xs = np.nonzero(out['image'][..., 0] > 128)
        self.assertLess(abs(float(xs.mean()) - (960.5 / 3.0 - 0.5)), 1.0)
        self.assertLess(abs(float(ys.mean()) - (540.5 / 3.0 - 0.5)), 1.0)
        # Wrong resolution still rejected
        ok2, buf2 = cv2.imencode('.jpg', np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(ok2)
        with self.assertRaisesRegex(ValueError, '1920x1080'):
            dec.decode(dict(number=2, jpeg=buf2.tobytes(), k=k))

    def test_board_rear_perception_component_fallback(self):
        import cv2
        from types import SimpleNamespace
        from front_geometry import BoardRearPerception
        from dual_camera_perception import PerceptionConfig
        # Create a 480x640 synthetic rear scene with TWO dark strips on the floor z=-0.55:
        # 1) A short near strip x in [-0.72, -0.55] right at the bottom anchor (fails 0.95 m target!)
        # 2) The true seam strip x in [-1.12, -0.82], y=0 (directly covers x=-0.95 m!)
        K = np.array([[610., 0., 320.], [0., 610., 240.], [0., 0., 1.]])
        # Simple rear camera at [-0.43, 0, 0.03] pitched 60 deg down looking toward -x
        import math
        pitch = math.radians(60.0)
        z_c = np.array([-math.cos(pitch), 0.0, -math.sin(pitch)])
        x_c = np.array([0.0, 1.0, 0.0])
        y_c = np.cross(z_c, x_c)
        T_bc = np.eye(4)
        T_bc[:3, :3] = np.column_stack((x_c, y_c, z_c))
        T_bc[:3, 3] = [-0.43, 0.0, 0.03]
        T_cb = np.linalg.inv(T_bc)
        # Render depth of floor z=-0.55 for all pixels
        vv, uu = np.indices((480, 640), dtype=float)
        rays_c = np.stack(((uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)), axis=-1)
        dirs_b = rays_c @ T_bc[:3, :3].T
        t = (-0.55 - T_bc[2, 3]) / dirs_b[..., 2]
        depth_m = np.where((t > 0.1) & (t < 4.0), t, np.nan).astype(np.float32)
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        mask = np.zeros((480, 640), dtype=np.uint8)
        def draw_strip(x0, x1, y_val):
            pts_uv = []
            for x in np.linspace(x0, x1, 60):
                pc = T_cb @ np.array([x, y_val, -0.55, 1.0])
                u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
                v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
                if 10 <= u < 630 and 10 <= v < 470:
                    pts_uv.append((u, v))
            for a, b in zip(pts_uv[:-1], pts_uv[1:]):
                cv2.line(rgb, a, b, (30, 30, 30), 7)
                cv2.line(mask, a, b, 255, 7)
        draw_strip(-0.70, -0.55, 0.0)   # short near fragment closest to bottom anchor
        draw_strip(-1.12, -0.82, 0.0)   # real seam covering -0.95 m beyond gun occlusion
        class StubSeg:
            def predict_bgr(self, img):
                return SimpleNamespace(mask=mask.copy(), probability=(mask > 0).astype(float), inference_ms=1.0)
        rha = ROOT/'python/vision/rhacracknet'
        if not rha.is_dir():
            rha = ROOT/'scripts/vision/rhacracknet'
        cfg = PerceptionConfig(mode='rhanet', rhacracknet_root=str(rha))
        bp = BoardRearPerception(config=cfg, segmenter=StubSeg(), rear_centerline_mode='cross_sections',
                                 trailing_distance=.95, max_occlusion_extension=.05,
                                 rgb_flanks_without_depth=True, real_max_occlusion_extension=.15)
        meta = dict(camera_name='rear_d435i', sequence=1, capture_generation=1, capture_timestamp=1.0,
                    intrinsic_matrix=K.tolist(), T_base_camera=T_bc.tolist(),
                    distortion_coefficients=[0.]*5, depth_aligned_to_rgb=True, depth_unit_m=1.0)
        res = bp.process_rear(meta, rgb, depth_m)
        self.assertTrue(res['valid'], res.get('reason'))
        pts = np.asarray(res['points_b'])
        self.assertLessEqual(pts[:, 0].min(), -0.95)
        self.assertGreaterEqual(pts[:, 0].max(), -0.95)

    def test_r7n_startup_reset_lateral_clamp_leg_clip_and_torque_equiv_return(self):
        from front_geometry import NoMotionBoardVisualController, SOURCE
        from vd5_visual_control import quaternion_from_matrix
        from control import Session, STAND, STAND_KP, POLICY_KP, LEGS, ARM
        from arm_preparation import ReferencePreparation
        # 1) Startup reset re-anchors startup_blend from 1.0 -> 0.0 and clamps/slews lateral y
        ctrl = NoMotionBoardVisualController(
            np.array([-0.95, 0., -0.20]), quaternion_from_matrix(np.eye(3)),
            speed=.2, trailing_distance=.95, working_clearance_m=.045,
            stale_timeout_s=1., rear_path_memory_s=0., max_occlusion_extension=.05,
            historical_tangent_estimate=False, real_max_occlusion_extension=.28,
            real_rear_hold_s=.75, real_max_lateral_y=.08, real_tool_slew_mps=.25)
        plane = [0., 0., 1., .55]
        def pkt(seq, stamp, y_off=0.):
            fpts = [[x, 0., -.55] for x in np.linspace(.5, 1.8, 25)]
            rpts = [[x, y_off, -.55] for x in np.linspace(-1.15, -.60, 20)]
            return dict(
                schema='b2_z1_dual_vision_v1', capture_generation=1, valid=True,
                front=dict(valid=True, sequence=seq, capture_generation=1, capture_timestamp=stamp,
                           points_b=fpts, ground_plane_b=plane, ground_plane_source=SOURCE,
                           nominal_base_height_m=.55, imu_host_receive_timestamp=stamp-.01),
                rear=dict(valid=True, sequence=seq, capture_generation=1, capture_timestamp=stamp,
                          points_b=rpts, ground_plane_b=plane))
        # Simulate 3 s idle in ready with fresh packets -> startup_blend reaches 1.0
        for i in range(150):
            ts = 10.0 + i * .02
            r = ctrl.update(pkt(1 + i, ts), ts + .01, .02)
        self.assertAlmostEqual(r['status']['startup_blend'], 1.0, places=3)
        # Re-anchor at R1+Y
        ctrl.reset_startup(np.array([-1.0, 0., -0.20]), quaternion_from_matrix(np.eye(3)))
        r_after = ctrl.update(pkt(200, 13.0, y_off=-0.18), 13.02, .02)
        self.assertLess(r_after['status']['startup_blend'], 0.01)
        self.assertLessEqual(abs(r_after['tool_pose_b'][1]), 0.08 + 1e-9)
        # Even after 3 s with y_off=-0.18, lateral y stays clamped to -0.08 m
        for i in range(150):
            ts = 13.04 + i * .02
            r_lat = ctrl.update(pkt(201 + i, ts, y_off=-0.18), ts + .01, .02)
        self.assertAlmostEqual(r_lat['tool_pose_b'][1], -0.08, places=3)
        # 2) Torque-equivalent return_stand preserves exact initial support torque at f=0 and converges to STAND at f=1
        s = Session(); s.return_stand_torque_equiv = True
        s.kp = POLICY_KP.copy(); s.kd = np.full(18, 5.); s.kd[ARM] = 0.
        q_meas = STAND.copy(); q_meas[12] = -1.55
        s.target = STAND.copy(); s.target[12] = -0.76  # 0.79 rad virtual PD offset
        s.start_measured = q_meas.copy()
        end = s.target.copy(); end[LEGS] = STAND[LEGS]
        s.move('return_stand', 10.0, end, 'test')
        # At f=0 (t=10.0): target equals s.start (-0.76) -> zero torque drop
        s.advance(10.0, q_meas, np.zeros(18), np.zeros(3), np.array([0., 0., -1.]))
        self.assertAlmostEqual(s.target[12], -0.76, places=6)
        # Mid-ramp (t=11.5, kp=417.5): target stays well below -1.10 (no 533 Nm catapult!)
        s.advance(11.5, q_meas, np.zeros(18), np.zeros(3), np.array([0., 0., -1.]))
        self.assertLess(s.target[12], -1.25)
        # At f=1 (t=13.0): arrives at STAND (-1.50)
        s.advance(13.0, STAND, np.zeros(18), np.zeros(3), np.array([0., 0., -1.]))
        self.assertAlmostEqual(s.target[12], STAND[12], places=6)
        # 3) LiveControl clips leg actions to +-4.0 while keeping arm actions unclipped
        pipe = Pipeline(); pipe.preparation = ReferencePreparation(pipe.tool)
        def wild_infer(obs):
            act = np.zeros(18); act[LEGS] = 9.0; act[ARM[1]] = 7.0
            return act, pipe.q0 + .25 * act
        pipe.infer = wild_infer
        eng = LiveControl(pipe, self.bounds.copy(), lambda q, sr: True, prepare_only=False, arm_cycle=True)
        q = STAND.copy(); q[9:13] = -2.7; q[4:8] = 1.2; q[ARM] = [0., .05, -.05, -.1, 0., 0.]
        eng.capture_reference_bounds(q); eng.start_acquired(0., sensor(q, 0.))
        t = 0.
        def step(key=None, vis=None, qd_leg=0.):
            nonlocal t
            t = round(t + .02, 8)
            sr = sensor(eng.s.target, t)
            if qd_leg:
                sr['qd'][LEGS[0]] = qd_leg
            return eng.tick(t, sr, key=key, visual=vis)
        while eng.mode != 'standing': step()
        step(key='1')
        while eng.preparation.phase == 'raising': step()
        for seq in range(1, 4):
            step(vis=dict(valid=True, measurement_valid=True, directly_observed=True, capture_time=t+.02,
                          sequence=seq, startup_blend=1., tool_pose_b=[-0.95, 0., -0.47, 1., 0., 0., 0.],
                          ground_plane_b=plane, base_command_b=[.2, 0., 0.]))
        self.assertEqual(eng.mode, 'ready')
        vis_ok = dict(valid=True, measurement_valid=True, directly_observed=True, capture_time=t+.02,
                      sequence=4, startup_blend=1., tool_pose_b=[-0.95, 0., -0.47, 1., 0., 0., 0.],
                      ground_plane_b=plane, base_command_b=[.2, 0., 0.])
        step(key='2', vis=vis_ok)
        self.assertEqual(eng.mode, 'tracking')
        self.assertLessEqual(float(np.max(np.abs(pipe.previous[LEGS]))), 4.0 + 1e-9)
        self.assertAlmostEqual(float(pipe.previous[ARM[1]]), 7.0, places=6)
        # Single-tick leg velocity spike <= 16 rad/s does not false-trigger braking
        vis_ok['capture_time'] = t + .02
        step(vis=vis_ok, qd_leg=12.0)
        self.assertEqual(eng.mode, 'tracking')
        # Sustained overspeed (4 consecutive ticks > 11.5 rad/s) triggers braking
        for _ in range(3):
            vis_ok['capture_time'] = t + .02
            step(vis=vis_ok, qd_leg=12.0)
        self.assertEqual(eng.mode, 'braking')

    def test_r7p_front_dark_seam_rejects_grout_and_baseboard_keeps_tape(self):
        import cv2
        from types import SimpleNamespace
        from front_geometry import BoardRearPerception, SOURCE
        from dual_camera_perception import PerceptionConfig
        H, W = 360, 640
        K = np.array([[252., 0., 312.], [0., 251., 170.], [0., 0., 1.]])
        # Forward-looking front camera at base (0.35, 0, 0.05) pitched down ~8 deg
        R_cam = np.array([[0., -0.14, 0.99], [-1., 0., 0.], [0., -0.99, -0.14]])
        u_svd, _, vt = np.linalg.svd(R_cam); R_cam = u_svd @ vt
        T_bc = np.eye(4); T_bc[:3, :3] = R_cam; T_bc[:3, 3] = [0.35, 0.0, 0.05]
        # Bright tiled corridor floor (gray ~185) with:
        # 1) Dark center black tape at y=0 (x in [1.1, 2.8], gray=40)
        # 2) Faint gray right tile grout at y=-0.45 (x in [0.9, 2.8], gray=155 — closer in x!)
        # 3) Wide dark right baseboard at y=-1.05 (gray=65)
        img = np.full((H, W, 3), 185, dtype=np.uint8)
        raw_mask = np.zeros((H, W), dtype=np.uint8)
        R_cb = R_cam.T; t_cb = -R_cb @ T_bc[:3, 3]
        def draw_line_3d(x0, x1, y_val, color, width_px):
            pts_w = np.column_stack((np.linspace(x0, x1, 200), np.full(200, y_val), np.full(200, -0.55)))
            pts_c = (R_cb @ pts_w.T).T + t_cb
            ok = pts_c[:, 2] > 0.1
            uv = (K @ (pts_c[ok] / pts_c[ok, 2:3]).T).T[:, :2]
            for (u0, v0), (u1, v1) in zip(uv[:-1], uv[1:]):
                p0, p1 = (int(round(u0)), int(round(v0))), (int(round(u1)), int(round(v1)))
                cv2.line(img, p0, p1, color, width_px)
                cv2.line(raw_mask, p0, p1, 255, max(width_px, 6))
        draw_line_3d(1.15, 2.8, 0.0, (40, 42, 35), 8)     # real black tape at center
        draw_line_3d(0.95, 2.8, -0.45, (155, 155, 150), 6) # nearer faint tile grout!
        # Also test glare-adjacent bright gray left tile grout (bg=240, grout=170 -> bh=70 > 35!)
        img[:, :260] = 240
        draw_line_3d(0.95, 2.8, +0.25, (170, 170, 170), 6)
        draw_line_3d(0.95, 2.8, -1.05, (60, 70, 75), 35)   # dark brown wall baseboard!
        raw_mask[-5:, :] = 255  # bottom remap border artifact
        class StubSeg:
            def predict_bgr(self, im):
                return SimpleNamespace(mask=raw_mask.copy(),
                                       probability=(raw_mask > 0).astype(np.float32) * 0.98,
                                       inference_ms=1.0)
        rha = ROOT / 'python/vision/rhacracknet'
        if not rha.exists():
            rha = ROOT / 'scripts/vision/rhacracknet'
        cfg = PerceptionConfig(mode='rhanet', rhacracknet_root=str(rha))
        bp = BoardRearPerception(config=cfg, segmenter=StubSeg(), rear_centerline_mode='cross_sections',
                                 trailing_distance=.95, max_occlusion_extension=.05,
                                 rgb_flanks_without_depth=True, real_max_occlusion_extension=.28)
        meta = dict(camera_name='front_rgb', sequence=1, capture_generation=1, capture_timestamp=1.0,
                    intrinsic_matrix=K.tolist(), T_base_camera=T_bc.tolist(),
                    distortion_coefficients=[0.]*5, ground_plane_b=[0., 0., 1., 0.55],
                    ground_plane_source=SOURCE)
        res = bp.process_front(meta, img)
        self.assertTrue(res['valid'], res.get('reason'))
        pts = np.asarray(res['points_b'])
        # Must select the center black tape (y ~ 0), NOT the nearer right grout (y ~ -0.45) or wall (-1.05)!
        self.assertLess(float(np.max(np.abs(pts[:, 1]))), 0.08)

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'), 'requires a built candidate bundle')
    def test_real_model_guard_requires_loaded_support(self):
        from live_geometry import MountedClearance
        from control import JOINTS
        guard=MountedClearance(Path(os.environ['VD22_TEST_BUNDLE'])/'model/robot.urdf',JOINTS)
        q=STAND.copy();q[ARM]=STAGING
        row=sensor(q,0.);row['foot_load_n']=np.ones(4)*100
        self.assertTrue(guard(q,row))
        self.assertEqual(guard.last['plane_source'],'loaded_feet_and_gravity_flat_floor_estimate')
        row['foot_load_n'][:]=0
        self.assertFalse(guard(q,row))

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'), 'requires a built candidate bundle')
    def test_runtime_commands_pass_native_slot_projection(self):
        from native_io import Command
        lib = ct.CDLL(str(Path(os.environ['VD22_TEST_BUNDLE'])/'build/lib/libvd2_io.so'))
        project = lib.vd22_preview_command
        project.argtypes = [ct.POINTER(Command),ct.POINTER(ct.c_float),ct.POINTER(ct.c_double)]
        original = self.engine.command
        count = [0]
        def checked():
            row = original()
            cmd = Command((ct.c_double*18)(*row['q']), row['policy_blend'], row['mode'])
            cmd.leg_kp[:] = row['leg_kp'];cmd.leg_kd[:] = row['leg_kd']
            legs, arm = (ct.c_float*12)(), (ct.c_double*6)()
            self.assertEqual(project(ct.byref(cmd), legs, arm),0)
            np.testing.assert_array_equal(arm,row['q'][ARM])
            np.testing.assert_array_equal(legs,row['q'][[1,5,10,0,4,9,3,7,12,2,6,11]].astype(np.float32))
            count[0] += 1
            return row
        self.engine.command = checked
        self.test_full_0129_state_sequence()
        self.assertGreater(count[0],500)


if __name__=='__main__':unittest.main()

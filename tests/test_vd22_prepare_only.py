"""Preparation-only policy isolation and conservative geometry regression."""
import os
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(ROOT/'python/vision'),
              str(ROOT/'deployment/vd22_real'),str(ROOT/'deployment/vd2_real/python'),
              str(ROOT/'scripts'),str(ROOT/'scripts/vision')]
from control import ARM,JOINTS,STAND
from arm_preparation import ArmPreparation,STAGING
from live_control import LiveControl
from live_geometry import AboveBaseClearance,MountedClearance


class DisabledTool:
    limits=np.array([[-3.,3.],[0.,3.],[-3.,0.],[-3.,3.],[-3.,3.],[-3.,3.]])
    def align_reference(self,*args):raise AssertionError('visual servo must not run')


class DisabledPipeline:
    def __init__(self):self.preparation=ArmPreparation(DisabledTool())
    def infer(self,*args):raise AssertionError('actor must not run')


class PrepareTests(unittest.TestCase):
    def test_reference_key_uses_current_measured_start(self):
        from arm_preparation import ReferencePreparation
        c,sense,t=self.standing_for_down();c.stand_only=False;c.arm_cycle=True
        c.preparation=ReferencePreparation(c.preparation.tool)
        actual=c.s.target.copy();actual[ARM[1]]+=.02
        c.reference_bounds_captured=True
        t+=.02;c.tick(t,sense(actual,t),key='1')
        np.testing.assert_array_equal(c.preparation.origin,actual[ARM])
        np.testing.assert_array_equal(c.s.target[ARM],actual[ARM])

    def test_reference_small_negative_start_survives_capture_unfold_return(self):
        from arm_preparation import ReferencePreparation
        pipe=DisabledPipeline();pipe.preparation=ReferencePreparation(pipe.preparation.tool)
        bounds=np.tile([-4.,5.],(18,1));bounds[ARM]=DisabledTool.limits
        c=LiveControl(pipe,bounds,lambda q,s:True,prepare_only=True,arm_cycle=True)
        q=STAND.copy();q[4:8]=1.2;q[9:13]=-2.7
        q[ARM]=[-.1276567,-.003811352886,-.18902184,.32906234,.09860546,-.10613967]
        def sense(q,t):
            return dict(q=q.copy(),qd=np.zeros(18),gyro_b=np.zeros(3),gravity_b=np.array([0,0,-1.]),z1_receipt=t,b2_receipt=t)
        c.pre_acquire(sense(q,0.));c.capture_reference_bounds(q)
        c.s.target=q.copy();c.s.transition('sdk_settle',0.,'test')
        c.start_acquired(0.,sense(q,0.));t=0.
        self.assertEqual(c.s.target[ARM[1]],q[ARM[1]])
        outside=q.copy();outside[ARM[1]]-=.001
        with self.assertRaises(ValueError):c.check_target(outside)
        c.check_target(outside,measured=True)
        while c.mode!='standing':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t));self.assertLess(t,10)
        t+=.02;c.tick(t,sense(c.s.target,t),key='1')
        while c.mode!='staging_hold':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t));self.assertLess(t,40)
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=True)
        while c.mode!='prone_hold':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t));self.assertLess(t,75)
        np.testing.assert_allclose(c.s.target[ARM],q[ARM],atol=1e-12)

    def test_reference_capture_rejects_large_offset_and_cannot_recapture(self):
        from arm_preparation import ReferencePreparation
        c,sense=self.make();c.preparation=ReferencePreparation(c.preparation.tool)
        q=c.s.prone.copy();q[ARM[1]]=-.21
        with self.assertRaises(ValueError):c.capture_reference_bounds(q)
        q[ARM[1]]=-.054226;q[ARM[2]]=.105249;c.capture_reference_bounds(q)
        with self.assertRaises(ValueError):c.capture_reference_bounds(q)

    def test_reference_unfold_return_cycle(self):
        from arm_preparation import ReferencePreparation
        c,sense,t=self.standing_for_down();c.stand_only=False;c.arm_cycle=True
        c.preparation=ReferencePreparation(c.preparation.tool)
        t+=.02;c.tick(t,sense(c.s.target,t),key='1')
        while c.mode!='staging_hold':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t))
            self.assertLess(t,40.)
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=True)
        self.assertIsInstance(c.preparation,ReferencePreparation)
        while c.mode!='prone_hold':
            t=round(t+.02,8);cmd=c.tick(t,sense(c.s.target,t))
            np.testing.assert_array_equal(cmd['arm_dq'],np.zeros(6))
            self.assertLess(t,75.)

    def test_reference_lowcmd_capture_waits_for_gain_ramp(self):
        from sdk_acquisition import AcquisitionSettle
        c,sense=self.make();g=AcquisitionSettle(0.,expected_mode=16,minimum_hold_s=5.)
        for i in range(252):
            t=i*.02;s=sense(c.s.prone,t);s.update(z1_mode=16,motor_health_ready=True,b2_flags=4)
            ready=g.update(t,s)
            if t<5.:self.assertFalse(ready)
        self.assertTrue(ready)

    def test_manual_capture_settle_accepts_standing_without_prone_requirement(self):
        from sdk_acquisition import AcquisitionSettle
        c,sense,t=self.standing_for_down()
        gate=AcquisitionSettle(t,require_prone=False)
        for i in range(18):
            now=t+i*.02;s=sense(c.s.target,now)
            s.update(z1_mode=2,motor_health_ready=True,b2_flags=4)
            ready=gate.update(now,s)
        self.assertTrue(ready)
        gate=AcquisitionSettle(now,require_prone=False)
        s['z1_mode']=1
        with self.assertRaisesRegex(ValueError,'controller mode'):
            gate.update(now,s)

    def test_prepare_position_velocity_and_stop(self):
        c,sense,t=self.standing_for_down();c.stand_only=False;c.arm_cycle=True
        t+=.02;c.tick(t,sense(c.s.target,t),key='1')
        for _ in range(101):
            t=round(t+.02,8);cmd=c.tick(t,sense(c.s.target,t))
            np.testing.assert_array_equal(cmd['arm_dq'],np.zeros(6))
        t+=.02;cmd=c.tick(t,sense(c.s.target,t))
        p=c.preparation;u=p.progress_time/p.duration
        np.testing.assert_allclose(cmd['arm_dq'],(p.goal-p.origin)*6*u*(1-u)/p.duration*p.progress_rate)
        self.assertGreater(np.max(np.abs(cmd['arm_dq'])),0)
        self.assertLessEqual(np.max(np.abs(cmd['arm_dq'])),.15)
        delta=np.max(np.abs(p.goal-p.origin))
        self.assertLessEqual(1.5*delta/p.duration,.150001)
        self.assertLessEqual(6*delta/p.duration**2,.100001)
        t+=.02;cmd=c.tick(t,sense(c.s.target,t),key='9')
        np.testing.assert_array_equal(cmd['arm_dq'],np.zeros(6))

    def test_sdk_settle_transient_then_stable(self):
        from sdk_acquisition import AcquisitionSettle
        gate=AcquisitionSettle(0.)
        c,sense=self.make()
        q=c.s.prone.copy()
        for i in range(18):
            t=i*.02;s=sense(q,t)
            s.update(z1_mode=2,motor_health_ready=True,b2_flags=4)
            if i==0:s['qd'][ARM[2]]=-.322
            ready=gate.update(t,s)
            if i<16:self.assertFalse(ready)
        self.assertTrue(ready)
        c.s.transition('sdk_settle',t,'settled')
        c.start_acquired(t,s)
        self.assertEqual(c.mode,'pre_stand')

    def test_sdk_settle_timeout_cancel_and_mode_loss(self):
        from sdk_acquisition import AcquisitionSettle
        c,sense=self.make()
        for kind in ('moving','cancel','mode'):
            gate=AcquisitionSettle(0.)
            with self.assertRaises(ValueError):
                for i in range(102):
                    t=i*.02;s=sense(c.s.prone,t)
                    s.update(z1_mode=1 if kind=='mode' else 2,motor_health_ready=True,b2_flags=4)
                    if kind=='moving':s['qd'][ARM[2]]=.3
                    self.assertFalse(gate.update(t,s,'9' if kind=='cancel' else None))

    def test_arm_cycle_unfold_return_then_lower(self):
        c,sense,t=self.standing_for_down()
        c.stand_only=False;c.arm_cycle=True
        legs=c.s.target.copy()
        t+=.02;c.tick(t,sense(c.s.target,t),key='1')
        while c.mode!='staging_hold':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t))
            self.assertLess(t,45.)
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=True)
        self.assertEqual(c.mode,'arm_return_vd22')
        from control import LEGS
        while c.mode=='arm_return_vd22':
            t=round(t+.02,8)
            c.tick(t,sense(c.s.target,t),key='9',request_down=True)
            np.testing.assert_array_equal(c.s.target[LEGS],legs[LEGS])
            self.assertLess(t,80.)
        self.assertEqual(c.mode,'lowering')
        np.testing.assert_allclose(c.s.target[ARM],c.s.prone[ARM])
        while c.mode=='lowering':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t))
            self.assertLess(t,90.)
        self.assertEqual(c.mode,'prone_hold')

    def test_arm_cycle_return_stop_and_path_rejection(self):
        c,sense,t=self.stage();c.arm_cycle=True
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=True)
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=False)
        self.assertEqual(c.mode,'held')
        c,sense,t=self.standing_for_down();c.stand_only=False;c.arm_cycle=True
        c.guard=lambda q,s: abs(q[ARM[1]]-.9)>.02
        t+=.02
        with self.assertRaisesRegex(ValueError,'path clearance'):
            c.tick(t,sense(c.s.target,t),key='1')
            for _ in range(101):
                t=round(t+.02,8);c.tick(t,sense(c.s.target,t))
        self.assertEqual(c.mode,'held')

    def test_explicit_ctrl_c_exits_but_disconnect_only_stops(self):
        import signal
        from run_real import ExitSignals
        for other in (signal.SIGTERM,signal.SIGHUP):
            state=ExitSignals()
            state.handle(other)
            self.assertTrue(state.stop.is_set())
            self.assertFalse(state.exit.is_set())
            state.handle(signal.SIGINT)
            self.assertTrue(state.exit.is_set())
        state=ExitSignals()
        state.handle(signal.SIGINT)
        state.handle(signal.SIGINT)
        self.assertTrue(state.exit.is_set())
        self.assertFalse(state.stop.is_set())

    def standing_for_down(self):
        c,sense=self.make()
        c.stand_only=True
        t=0.
        while c.mode!='standing':
            t=round(t+.02,8)
            c.tick(t,sense(c.s.target,t))
            self.assertLess(t,10.)
        return c,sense,t

    def test_stand_only_explicit_down_retains_arm_and_holds_prone(self):
        c,sense,t=self.standing_for_down()
        arm=c.s.target[ARM].copy()
        start=c.s.target.copy()
        t+=.02
        c.tick(t,sense(start,t),key='9',request_down=True)
        self.assertEqual(c.mode,'lowering')
        np.testing.assert_allclose(c.s.target,start)
        entered=c.s.entered
        for _ in range(260):
            t=round(t+.02,8)
            previous=c.s.target.copy()
            c.tick(t,sense(previous,t),key='9',request_down=True)
            np.testing.assert_array_equal(c.s.target[ARM],arm)
            self.assertLess(np.max(np.abs(c.s.target-previous)),.025)
            if c.mode=='lowering':self.assertEqual(c.s.entered,entered)
        self.assertEqual(c.mode,'prone_hold')
        self.assertTrue(c.acquired)
        np.testing.assert_allclose(c.s.target,c.s.prone)

    def test_signal_stop_during_lowering_holds_without_continuing(self):
        c,sense,t=self.standing_for_down()
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=True)
        t+=.02;c.tick(t,sense(c.s.target,t))
        previous=c.s.target.copy()
        t+=.02;c.tick(t,sense(previous,t),key='9',request_down=False)
        self.assertEqual(c.mode,'held')
        np.testing.assert_array_equal(c.s.target,previous)
        t+=.02;c.tick(t,sense(previous,t),key='9',request_down=True)
        self.assertEqual(c.mode,'held')

    def test_down_rejects_displaced_arm_and_fault(self):
        for fault in (False,True):
            c,sense,t=self.standing_for_down()
            previous=c.s.target.copy()
            t+=.02;s=sense(previous,t)
            if fault:s['fault']=True
            else:s['q'][ARM[0]]+=.06
            with self.assertRaises(ValueError):
                c.tick(t,s,key='9',request_down=True)
            self.assertEqual(c.mode,'held')
            np.testing.assert_array_equal(c.s.target,previous)

    def test_sdk_wait_ack_enters_real_stand_state(self):
        c,sense=self.make()
        q=c.s.target.copy()
        c.s.transition('sdk_wait',0.,'waiting')
        c.start_acquired(.02,sense(q,.02))
        self.assertEqual(c.mode,'pre_stand')
        c.hold(.03,'stop')
        with self.assertRaises(ValueError):
            c.start_acquired(.04,sense(q,.04))
    def test_prepare_feedback_does_not_fabricate_forces(self):
        from run_real import FeedbackPump
        class State:
            foot_force=[485,494,537,513]
        pump=FeedbackPump(None,None,None,None,None,allow_motion=False)
        fields=pump.force_fields(State())
        self.assertEqual(set(fields),{'foot_counts_sdk_order'})
        np.testing.assert_array_equal(fields['foot_counts_sdk_order'],State.foot_force)
        self.assertFalse(pump.allow_motion)
        self.assertFalse(pump.enable_motion.is_set())

    def make(self):
        q=STAND.copy();q[9:13]=-2.7;q[4:8]=1.2;q[ARM]=[0,.3,-.3,0,0,0]
        limits=np.tile([-4.,5.],(18,1));limits[ARM]=DisabledTool.limits
        c=LiveControl(DisabledPipeline(),limits,lambda q,s:True,prepare_only=True)
        def sense(q,t):
            return dict(q=q.copy(),qd=np.zeros(18),gravity_b=np.array([0,0,-1.]),
                        gyro_b=np.zeros(3),b2_receipt=t,z1_receipt=t)
        c.start_acquired(0.,sense(q,0.))
        return c,sense

    def stage(self):
        c,sense=self.make();t=0.
        while c.mode!='standing':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t),key='2')
            self.assertLess(t,10)
        t+=.02;c.tick(t,sense(c.s.target,t),key='1')
        while c.mode!='staging_hold':
            t=round(t+.02,8)
            c.tick(t,sense(c.s.target,t),key='2',visual={'valid':True})
            self.assertLess(t,45)
        return c,sense,t

    def test_no_force_actor_or_visual_servo_and_stop(self):
        c,sense,t=self.stage()
        np.testing.assert_allclose(c.s.target[ARM],STAGING)
        for _ in range(10):
            t+=.02;c.tick(t,sense(c.s.target,t),key='2',visual={'valid':True})
        self.assertEqual(c.mode,'staging_hold')
        self.assertFalse(c.preparation.ready)
        before=c.s.target.copy()
        t+=.02;c.tick(t,sense(before,t),key='9')
        self.assertEqual(c.mode,'held')
        np.testing.assert_array_equal(c.s.target,before)

    def test_forced_tracking_state_is_rejected(self):
        c,sense,t=self.stage();c.s.mode='tracking'
        with self.assertRaisesRegex(ValueError,'forbidden'):
            c.tick(t+.02,sense(c.s.target,t+.02))
        self.assertEqual(c.mode,'held')

    def test_reference_stall_and_torque_guard_unloads_live_control_target(self):
        from arm_preparation import ReferencePreparation, WORK_HOVER
        c,sense,t=self.standing_for_down();c.stand_only=False;c.arm_cycle=True
        c.preparation=ReferencePreparation(c.preparation.tool)
        t+=.02;c.tick(t,sense(c.s.target,t),key='1')
        while c.mode!='staging_hold':
            t=round(t+.02,8);c.tick(t,sense(c.s.target,t))
            self.assertLess(t,30.)
        np.testing.assert_allclose(c.s.target[ARM],WORK_HOVER)
        t+=.02;c.tick(t,sense(c.s.target,t),key='9',request_down=True)
        self.assertEqual(c.mode,'arm_return_vd22')
        jammed=c.s.target.copy();jammed[ARM]=np.array([0.,2.212,-1.668,.451,0.,0.])
        with self.assertRaisesRegex(ValueError,'sustained high torque'):
            for _ in range(120):
                t=round(t+.02,8)
                s=sense(jammed,t)
                s['tau']=np.zeros(18);s['tau'][ARM[1]]=51.5
                c.tick(t,s)
        self.assertEqual(c.mode,'held')
        np.testing.assert_allclose(c.s.target[ARM],jammed[ARM])

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'),'requires candidate model')
    def test_link03_recorded_starts_round_geometry_and_midcurve_relief(self):
        from arm_preparation import ReferencePreparation, V12_UNFOLDED, WORK_HOVER
        guard=AboveBaseClearance(Path(os.environ['VD22_TEST_BUNDLE'])/'model/robot.urdf',JOINTS)
        full=np.array([.041740924,-.050587147,.059765428,-.069045752,
            .774583459,.832159042,.770569682,.762925267,-.034160573,
            -1.585549951,-1.564314008,-1.602503896,-1.586492777,
            .003398358,-.039529506,-.086569771,.034195974,.010967959])
        sensor=dict(q=full.copy(),qd=np.zeros(18),gravity_b=-np.array([
            .013311515747924373,-.01742504000167967,.9997595568582641]))
        captured=np.array([-.03418417275,-.00161362893,-.03868581355,-.08838105202,.03419007361,.01106235757])
        c=ReferencePreparation(DisabledTool());c._segment(captured,V12_UNFOLDED,.28)
        c.segment_offset=np.array([0.,.15,-.30,-.35,0.,0.])
        full[ARM]=c.curve(.43);guard(full,sensor)
        # Bound cannot exceed independent offline cylinder-distance upper bound.
        self.assertLessEqual(guard.last['body_lower_bound_m'],.005324444)
        self.assertGreater(guard.last['body_lower_bound_m'],.005)
        for start in (captured,sensor['q'][ARM].copy()):
            for a,b,spd in [(start,WORK_HOVER,.62),(WORK_HOVER,start,.62)]:
                c=ReferencePreparation(DisabledTool());c._segment(a,b,spd)
                for u in np.linspace(0,1,301):
                    full[ARM]=c.curve(u)
                    self.assertTrue(guard(full,sensor),str(guard.last))
                    self.assertGreater(guard.last['body_lower_bound_m'],.025)

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'),'requires candidate model')
    def test_recorded_real_stand_full_unfold_and_return_clearance(self):
        from arm_preparation import ReferencePreparation, V12_ORIGINAL, WORK_HOVER
        guard=AboveBaseClearance(Path(os.environ['VD22_TEST_BUNDLE'])/'model/robot.urdf',JOINTS)
        # live_b2ksdumh, first rejected preflight sample. No invented contacts.
        full=np.array([.051558405,-.052402347,.054140836,-.055418909,
            .780796051,.800047755,.783685207,.779185534,-.033139884,
            -1.587179899,-1.576090574,-1.590935111,-1.585278392,
            .074905463,-.051323459,-.054668877,.050479770,.008920684])
        normal=np.array([.0038004719166683473,-.01341954224977252,.9999027314189202])
        sensor=dict(q=full.copy(),qd=np.zeros(18),gravity_b=-normal)
        start=np.array([-.0331752859,.0718552023,-.0500431806,-.0575952418,.0504738688,.0086256908])
        full[ARM]=V12_ORIGINAL+np.array([0,0,0,-.06,0,0])
        self.assertFalse(guard(full,sensor)) # reproduce old endpoint failure
        # Also verify r4-calibrated drooped WORK_HOVER equilibrium passes floor guard.
        drooped_work=WORK_HOVER+np.array([0.,.11,.025,.01,0.,0.])
        full[ARM]=drooped_work
        self.assertTrue(guard(full,sensor),str(guard.last))
        minima=[float('inf'),float('inf')]
        for a,b,spd in [(start,WORK_HOVER,.62),(drooped_work,start,.62)]:
            c=ReferencePreparation(DisabledTool());c._segment(a,b,spd)
            for u in np.linspace(0,1,301):
                full[ARM]=c.curve(u)
                self.assertTrue(guard(full,sensor),str(guard.last))
                minima=np.minimum(minima,[guard.last['floor_lower_bound_m'],guard.last['body_lower_bound_m']])
        self.assertGreater(minima[0],.18)
        self.assertGreater(minima[1],.025)

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'),'requires candidate model')
    def test_model_two_segment_unfold_and_return(self):
        from arm_preparation import ReferencePreparation, WORK_HOVER
        model=Path(os.environ['VD22_TEST_BUNDLE'])/'model/robot.urdf'
        guard=AboveBaseClearance(model,JOINTS)
        full=STAND.copy()
        start=np.array([-.127674,-.00379,-.18902,.32908,.09860,-.10614])
        sensor=dict(q=full.copy(),qd=np.zeros(18),gravity_b=np.array([0,0,-1.]))
        def clear(arm):
            full[ARM]=arm
            return guard(full,sensor)
        for goal in (None,start):
            c=ReferencePreparation(DisabledTool())
            c.entry_bounds=DisabledTool.limits.copy();c.entry_bounds[1,0]=start[1]
            q=start.copy() if goal is None else WORK_HOVER.copy()
            c.begin(0.,q,np.zeros(6),feedback_time=0.,standing=True,clearance=clear,goal=goal)
            t=0.
            while c.phase=='raising':
                t=round(t+.02,8)
                q=c.tick(t,c.reference.copy(),np.zeros(6),feedback_time=t,
                         standing=True,clearance=clear)
                self.assertLess(t,35.)
            np.testing.assert_allclose(q,WORK_HOVER if goal is None else start,atol=1e-12)

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'),'requires candidate model')
    def test_model_guard_works_without_foot_pressure_but_rejects_low_tube(self):
        model=Path(os.environ['VD22_TEST_BUNDLE'])/'model/robot.urdf'
        guard=AboveBaseClearance(model,JOINTS)
        q=STAND.copy();q[ARM]=STAGING
        sensor=dict(q=q.copy(),qd=np.zeros(18),gravity_b=np.array([0,0,-1.]))
        self.assertTrue(guard(q,sensor))
        self.assertFalse(guard.last['ground_measured'])
        self.assertEqual(guard.last['plane_source'],'four_feet_kinematic_ASSUMED_level_support')
        self.assertGreater(guard.last['floor_lower_bound_m'],.03)
        # Exact failed arm pose must no longer be rejected by the base plane.
        q[ARM]=[-.1184,.3979,-.2102,.2292,.0876,-.0973]
        self.assertTrue(guard(q,sensor))
        self.assertGreater(guard.last['body_lower_bound_m'],.005)
        # Prone mode retains the conservative fallback, with no fake contacts.
        sensor['q'][4:8]=1.2;sensor['q'][9:13]=-2.7
        # This downward pose puts the long tube below the base-origin plane.
        q[ARM]=[0.,.3,-.3,1.5,0.,0.]
        self.assertFalse(guard(q,sensor))
        self.assertLess(guard.last['base_origin_plane_clearance_m'],.03)
        sensor['gravity_b']=np.array([1.,0,0])
        self.assertFalse(guard(q,sensor))

    @unittest.skipUnless(os.environ.get('VD22_TEST_BUNDLE'),'requires candidate model')
    def test_reference_unfold_guard_matches_v12_resting_pose_and_keeps_tilt_gate(self):
        from live_geometry import ReferenceUnfoldGuard
        model=Path(os.environ['VD22_TEST_BUNDLE'])/'model/robot.urdf'
        guard=ReferenceUnfoldGuard(model,JOINTS)
        # Recorded passive resting pose from live_wu1fm03z (false URDF link03 hit)
        q=np.array([.283,-.299,.288,-.297,1.218,1.214,1.212,1.214,-.0537,
                    -2.807,-2.807,-2.793,-2.803,-.0542,.141,-.488,-.0064,-.0325])
        sensor=dict(q=q.copy(),qd=np.zeros(18),gravity_b=np.array([0.,0.,-1.]))
        self.assertTrue(guard(q,sensor))
        self.assertFalse(guard.last['urdf_model_valid'])
        self.assertEqual(guard.last['policy'],'v12_reference_monitor_only')
        # Attitude/tilt safety gate remains strictly enforced.
        sensor['gravity_b']=np.array([.5,0.,-.8660254])
        self.assertFalse(guard(q,sensor))


if __name__=='__main__':unittest.main()

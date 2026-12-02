"""VD16 evaluation identity and image-driven defaults, without a simulator."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import deploy_vd12_vision as vision
import play_vd12_mujoco as replay
import vd15_mujoco_contract as previous
import vd16_mujoco_contract as backend

evaluation = backend.evaluation
sys.path.insert(0, str(evaluation.ROOT / 'scripts/diagnostics'))
import play_vd12_checked as isaac

SAVED = replay.load_yaml(backend.DEFAULT_CHECKPOINT.parent / 'params/env.yaml')
AGENT = replay.load_yaml(backend.DEFAULT_CHECKPOINT.parent / 'params/agent.yaml')


def fixture():
    saved = deepcopy(SAVED)
    checkpoint = dict(training_experiment_name=evaluation.EXPERIMENT, iter=6599,
        vd13_mount_profile=deepcopy(saved['vd13_mount_profile']),
        vd14_posture_profile=deepcopy(saved['vd14_posture_profile']),
        vd15_gait_profile=deepcopy(saved['vd15_gait_profile']),
        vd16_balance_profile=deepcopy(saved['vd16_balance_profile']),
        vd12_geometry_profile=deepcopy(saved['vd12_geometry_profile']),
        vd5_curriculum_state=dict(version=1, startup_profile=deepcopy(evaluation.STARTUP_PROFILE),
            ground_transition_steps=20000, ground_blend=1., seam_trailing_distance_m=.95))
    return checkpoint, deepcopy(AGENT), saved, deepcopy(saved['vd12_geometry_profile'])


class VD16Entries(unittest.TestCase):
    def check_both(self, values, reject=False):
        checkpoint, agent, saved, profile = values
        calls = (lambda: backend.validate_checkpoint(checkpoint, agent, saved, profile),
                 lambda: isaac.validate_checkpoint(checkpoint, agent, profile, saved, version=16))
        for call in calls:
            if reject:
                with self.assertRaises(ValueError):
                    call()
            else:
                call()

    def test_actual_identity_on_both_sides_without_mutation(self):
        values = fixture()
        before = deepcopy(values)
        self.check_both(values)
        self.assertEqual(values, before)

    def test_actual_final_default_never_redirects_previous_versions(self):
        self.assertEqual(backend.DEFAULT_CHECKPOINT.name, 'model_6599.pt')
        self.assertEqual(vision.parse([], version=16).checkpoint, backend.DEFAULT_CHECKPOINT)
        self.assertEqual(replay.parse([], version=16).checkpoint, backend.DEFAULT_CHECKPOINT)
        self.assertEqual(vision.parse([], version=15).checkpoint, previous.DEFAULT_CHECKPOINT)
        self.assertEqual(backend.URDF, previous.URDF)
        self.assertEqual(backend.TCP_POSITION, previous.TCP_POSITION)
        self.assertEqual(backend.WORK_DISTANCE_M, .95)

    def test_both_visual_windows_continuous_sensor_local_defaults(self):
        args = vision.parse([], version=16)
        self.assertEqual(args.duration, 0.)
        self.assertTrue(args.viewer)
        self.assertTrue(args.vision_window)
        self.assertEqual(args.motion_compensation, 'leg_imu')
        self.assertEqual(args.vision_mode, 'rhanet')
        self.assertEqual(args.vision_max_age, 1.)
        self.assertEqual(args.rear_path_memory_s, .6)
        self.assertEqual(args.rear_occlusion_extension, .05)
        self.assertFalse(args.historical_tangent_estimate)
        self.assertFalse(vision.parse(['--headless'], version=16).viewer)
        self.assertFalse(vision.parse(['--no-vision-window'], version=16).vision_window)
        self.assertEqual(vision.parse(['--duration', '30.02'], version=16).duration, 30.02)

    def test_copied_profiles_do_not_allow_old_actor_or_agent(self):
        for index, key in ((0, 'training_experiment_name'), (1, 'experiment_name')):
            for experiment in ('b2_z1_vd15_swing_rhythm_amp', 'b2_z1_vd5_world_seam_amp', None):
                values = fixture()
                values[index][key] = experiment
                with self.subTest(index=index, experiment=experiment):
                    self.check_both(values, reject=True)

    def test_new_profiles_and_actual_balance_settings_are_checked(self):
        for changed in ('profile', 'weight', 'function', 'command', 'selector', 'gait'):
            values = fixture()
            term = values[2]['rewards']['vd16_gait_balance_200hz']
            if changed == 'profile':
                values[0]['vd16_balance_profile']['height_weight'] = 99.
            elif changed == 'weight':
                term['weight'] = 0.
            elif changed == 'function':
                term['func'] = 'fake:function'
            elif changed == 'command':
                term['params']['command_name'] = 'fake'
            elif changed == 'selector':
                term['params']['sensor_cfg']['preserve_order'] = False
            else:
                term['params']['gait_profile']['contact_on_n'] = 100.
            with self.subTest(changed=changed):
                self.check_both(values, reject=True)

    def test_both_changed_landing_weights_and_thresholds_are_rejected(self):
        for name in ('vd9_foot_descent_200hz', 'vd11_foot_impact_200hz'):
            values = fixture()
            values[2]['rewards'][name]['weight'] = 0.
            self.check_both(values, reject=True)
        values = fixture()
        values[2]['rewards']['vd11_foot_impact_200hz']['params']['force_limit'] = 1000.
        self.check_both(values, reject=True)

    def test_inherited_posture_gait_curriculum_drive_not_bypassed(self):
        for key, field, value in (('vd14_posture_profile', 'front_min_width_m', .1),
                                  ('vd15_gait_profile', 'clearance_target_m', .1),
                                  ('vd5_curriculum_state', 'ground_blend', .9)):
            values = fixture()
            values[0][key][field] = value
            self.check_both(values, reject=True)
        values = fixture()
        self.assertTrue(backend.validate_saved_settings(values[2])['balance_profile_checked'])
        values[2]['scene']['robot']['actuators']['z1_motor1']['stiffness'] = 100.
        with self.assertRaises(ValueError):
            backend.validate_saved_settings(values[2])

    def test_wait_is_not_new_measurement_and_requires_zero_travel(self):
        result = dict(base_command_b=np.zeros(3), tool_pose_b=np.array([-.95, 0., -.5, 1., 0., 0., 0.]),
            status=dict(failure_code='rear_target_support_shortfall', control_state='rear_support_wait',
                runtime_must_terminate_on_invalid=False, valid=False, measurement_valid=False,
                measurement_is_new=False, rear_target_held=True))
        self.assertTrue(vision.rear_support_wait_can_step(result, version=16, motion_compensation='leg_imu'))
        result['status']['measurement_is_new'] = True
        self.assertFalse(vision.rear_support_wait_can_step(result, version=16, motion_compensation='leg_imu'))

    def test_entry_wrappers_use_correct_version_and_interpreter(self):
        for path in (ROOT/'scripts/play_vd16_mujoco_truth.py', ROOT/'scripts/deploy_vd16_vision.py',
                     evaluation.ROOT/'scripts/diagnostics/play_vd16_checked.py'):
            self.assertIn('main(version=16)', path.read_text())
        self.assertIn('envs/crack_vision/bin/python', (ROOT/'scripts/deploy_vd16_vision.sh').read_text())
        self.assertIn('VD16_PLAY_RESULT_FILE', (evaluation.ROOT/'scripts/play_vd16.sh').read_text())


if __name__ == '__main__':
    unittest.main()

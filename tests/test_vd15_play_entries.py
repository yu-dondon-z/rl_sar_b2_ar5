"""VD15 final identities and inherited, image-driven simulation defaults."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import deploy_vd12_vision as vision
import play_vd12_mujoco as replay
import vd14_mujoco_contract as previous
import vd15_mujoco_contract as backend

evaluation = backend.evaluation
sys.path.insert(0, str(evaluation.ROOT / 'scripts/diagnostics'))
import play_vd12_checked as isaac

SAVED = replay.load_yaml(backend.DEFAULT_CHECKPOINT.parent / 'params/env.yaml')
AGENT = replay.load_yaml(backend.DEFAULT_CHECKPOINT.parent / 'params/agent.yaml')


def fixture():
    saved = deepcopy(SAVED)
    checkpoint = dict(training_experiment_name=evaluation.EXPERIMENT, iter=7999,
        vd13_mount_profile=deepcopy(saved['vd13_mount_profile']),
        vd14_posture_profile=deepcopy(saved['vd14_posture_profile']),
        vd15_gait_profile=deepcopy(saved['vd15_gait_profile']),
        vd12_geometry_profile=deepcopy(saved['vd12_geometry_profile']),
        vd5_curriculum_state=dict(version=1, startup_profile=deepcopy(evaluation.STARTUP_PROFILE),
            ground_transition_steps=20000, ground_blend=1., seam_trailing_distance_m=.95))
    return checkpoint, deepcopy(AGENT), saved, deepcopy(saved['vd12_geometry_profile'])


class VD15Entries(unittest.TestCase):
    def check_both(self, values):
        checkpoint, agent, saved, profile = values
        backend.validate_checkpoint(checkpoint, agent, saved, profile)
        isaac.validate_checkpoint(checkpoint, agent, profile, saved, version=15)

    def reject_both(self, values):
        checkpoint, agent, saved, profile = values
        with self.assertRaises(ValueError):
            backend.validate_checkpoint(checkpoint, agent, saved, profile)
        with self.assertRaises(ValueError):
            isaac.validate_checkpoint(checkpoint, agent, profile, saved, version=15)

    def test_actual_vd15_identity_on_both_sides_without_mutation(self):
        values = fixture()
        before = deepcopy(values)
        self.check_both(values)
        self.assertEqual(values, before)

    def test_final_default_and_unchanged_mount_do_not_redirect_old_versions(self):
        self.assertEqual(backend.DEFAULT_CHECKPOINT.name, 'model_7999.pt')
        self.assertEqual(vision.parse([], version=15).checkpoint, backend.DEFAULT_CHECKPOINT)
        self.assertEqual(replay.parse([], version=15).checkpoint, backend.DEFAULT_CHECKPOINT)
        self.assertEqual(vision.parse([], version=14).checkpoint, previous.DEFAULT_CHECKPOINT)
        self.assertEqual(replay.parse([], version=14).checkpoint, previous.DEFAULT_CHECKPOINT)
        self.assertEqual(backend.URDF, previous.URDF)
        self.assertEqual(backend.ROBOT_VERSION, 'vd13')
        self.assertEqual(backend.TCP_POSITION, previous.TCP_POSITION)
        self.assertEqual(backend.WORK_DISTANCE_M, .95)

    def test_default_visual_runtime_is_continuous_both_windows_and_sensor_transport(self):
        args = vision.parse([], version=15)
        self.assertEqual(args.duration, 0.)
        self.assertTrue(args.viewer)
        self.assertTrue(args.vision_window)
        self.assertEqual(args.motion_compensation, 'leg_imu')
        self.assertEqual(args.vision_mode, 'rhanet')
        self.assertEqual(args.vision_max_age, 1.)
        self.assertEqual(args.rear_path_memory_s, .6)
        self.assertEqual(args.rear_occlusion_extension, .05)
        self.assertFalse(args.historical_tangent_estimate)
        self.assertFalse(vision.parse(['--headless'], version=15).viewer)
        self.assertFalse(vision.parse(['--no-vision-window'], version=15).vision_window)
        self.assertEqual(vision.parse(['--duration', '30.02'], version=15).duration, 30.02)

    def test_old_actor_or_agent_rejected_despite_copied_profiles(self):
        for index, key in ((0, 'training_experiment_name'), (1, 'experiment_name')):
            for version in ('b2_z1_vd14_posture_amp', 'b2_z1_vd5_world_seam_amp', None):
                values = fixture()
                values[index][key] = version
                with self.subTest(index=index, version=version):
                    self.reject_both(values)

    def test_changed_actual_gait_reward_or_declared_profile_is_rejected(self):
        for field in ('profile', 'weight', 'function', 'selector'):
            values = fixture()
            term = values[2]['rewards']['vd15_swing_clearance_200hz']
            if field == 'profile':
                values[0]['vd15_gait_profile']['clearance_target_m'] = .04
            elif field == 'weight':
                term['weight'] = 0.
            elif field == 'function':
                term['func'] = 'wrong:func'
            else:
                term['params']['asset_cfg']['body_names'] = ['FR_foot', 'FL_foot', 'RL_foot', 'RR_foot']
            with self.subTest(field=field):
                self.reject_both(values)

    def test_inherited_posture_curriculum_and_drive_still_checked(self):
        values = fixture()
        values[0]['vd14_posture_profile']['front_min_width_m'] = .2
        self.reject_both(values)
        values = fixture()
        values[0]['vd5_curriculum_state']['ground_blend'] = .9
        self.reject_both(values)
        values = fixture()
        self.assertTrue(backend.validate_saved_settings(values[2])['gait_profile_checked'])
        values[2]['scene']['robot']['actuators']['z1_motor1']['stiffness'] = 100.
        with self.assertRaises(ValueError):
            backend.validate_saved_settings(values[2])

    def test_wait_is_only_typed_invalid_zero_travel_and_not_new_measurement(self):
        result = dict(base_command_b=np.zeros(3), tool_pose_b=np.array([-.95, 0., -.5, 1., 0., 0., 0.]),
            status=dict(failure_code='rear_target_support_shortfall', control_state='rear_support_wait',
                runtime_must_terminate_on_invalid=False, valid=False, measurement_valid=False,
                measurement_is_new=False, rear_target_held=True))
        self.assertTrue(vision.rear_support_wait_can_step(result, version=15, motion_compensation='leg_imu'))
        for field, value in (('measurement_valid', True), ('measurement_is_new', True),
                             ('failure_code', 'stale_camera'), ('rear_target_held', False)):
            changed = deepcopy(result)
            changed['status'][field] = value
            self.assertFalse(vision.rear_support_wait_can_step(changed, version=15, motion_compensation='leg_imu'))
        result['base_command_b'][0] = .2
        self.assertFalse(vision.rear_support_wait_can_step(result, version=15, motion_compensation='leg_imu'))

    def test_wrappers_select_vd15_with_correct_environment(self):
        for path in (ROOT/'scripts/play_vd15_mujoco_truth.py', ROOT/'scripts/deploy_vd15_vision.py',
                     evaluation.ROOT/'scripts/diagnostics/play_vd15_checked.py'):
            self.assertIn('main(version=15)', path.read_text())
        self.assertIn('envs/crack_vision/bin/python', (ROOT/'scripts/deploy_vd15_vision.sh').read_text())


if __name__ == '__main__':
    unittest.main()

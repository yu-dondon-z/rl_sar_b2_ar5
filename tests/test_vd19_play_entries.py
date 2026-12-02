"""Reject mixed policy versions, stale objectives and altered drive settings."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import play_vd12_mujoco as replay
import vd14_mujoco_contract as previous
import vd19_mujoco_contract as backend

SAVED = replay.load_yaml(backend.DEFAULT_CHECKPOINT.parent / 'params/env.yaml')
AGENT = replay.load_yaml(backend.DEFAULT_CHECKPOINT.parent / 'params/agent.yaml')


def fixture():
    saved = deepcopy(SAVED)
    checkpoint = dict(training_experiment_name=backend.evaluation.EXPERIMENT, iter=4250,
        vd13_mount_profile=deepcopy(saved['vd13_mount_profile']),
        vd14_posture_profile=deepcopy(saved['vd14_posture_profile']),
        vd19_refinement_profile=deepcopy(saved['vd19_refinement_profile']),
        vd12_geometry_profile=deepcopy(saved['vd12_geometry_profile']),
        vd5_curriculum_state=dict(version=1,
            startup_profile=deepcopy(backend.evaluation.STARTUP_PROFILE),
            ground_transition_steps=20000, ground_blend=1., seam_trailing_distance_m=.95))
    return checkpoint, deepcopy(AGENT), saved, deepcopy(saved['vd12_geometry_profile'])


class VD19Entries(unittest.TestCase):
    def test_valid_identity_without_relabelling_or_mutating_metadata(self):
        values = fixture()
        before = deepcopy(values)
        backend.validate_checkpoint(*values)
        self.assertEqual(values, before)

    def test_reviewed_checkpoint_and_old_defaults_are_independent(self):
        self.assertEqual(replay.parse([], version=19).checkpoint, backend.DEFAULT_CHECKPOINT)
        self.assertEqual(backend.DEFAULT_CHECKPOINT.name, 'model_4250.pt')
        self.assertEqual(replay.parse([], version=14).checkpoint, previous.DEFAULT_CHECKPOINT)
        self.assertEqual(backend.URDF, previous.URDF)
        self.assertEqual(backend.TCP_POSITION, previous.TCP_POSITION)

    def test_old_policy_or_agent_rejected_even_with_copied_profiles(self):
        for index, key in ((0, 'training_experiment_name'), (1, 'experiment_name')):
            for version in ('b2_z1_vd14_posture_amp', 'b2_z1_vd16_load_balance_amp', None):
                values = fixture()
                values[index][key] = version
                with self.subTest(index=index, version=version), self.assertRaises(ValueError):
                    backend.validate_checkpoint(*values)

    def test_refinement_profiles_and_actual_rewards_are_checked(self):
        for mutation in ('profile', 'weight', 'function', 'command', 'selector'):
            values = fixture()
            term = values[2]['rewards']['vd19_swing_clearance_200hz']
            if mutation == 'profile':
                values[0]['vd19_refinement_profile']['clearance_target_m'] = .1
            elif mutation == 'weight':
                term['weight'] = 0.
            elif mutation == 'function':
                term['func'] = 'wrong:function'
            elif mutation == 'command':
                term['params']['command_name'] = 'ee_target'
            else:
                term['params']['sensor_cfg']['body_names'].reverse()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                backend.validate_checkpoint(*values)
        values = fixture()
        values[2]['rewards']['vd19_working_yaw']['params']['profile']['yaw_weight'] = 0.
        with self.assertRaises(ValueError):
            backend.validate_checkpoint(*values)

    def test_posture_landing_and_unfinished_curriculum_are_rejected(self):
        for key, field, value in (('vd14_posture_profile', 'front_min_width_m', .1),
                                  ('vd13_mount_profile', 'clamp_to_tip_m', .8),
                                  ('vd5_curriculum_state', 'ground_blend', .9)):
            values = fixture()
            values[0][key][field] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                backend.validate_checkpoint(*values)
        values = fixture()
        values[2]['rewards']['vd11_foot_impact_200hz']['weight'] = 0.
        with self.assertRaises(ValueError):
            backend.validate_checkpoint(*values)

    def test_prior_experimental_objectives_cannot_be_smuggled_into_vd19(self):
        for name in ('vd15_gait_profile', 'vd16_balance_profile', 'vd17_reference_profile', 'vd18_tracking_profile'):
            values = fixture()
            values[0][name] = {'version': 1}
            with self.subTest(name=name), self.assertRaises(ValueError):
                backend.validate_checkpoint(*values)

    def test_changed_physics_or_observation_contract_cannot_bypass_validation(self):
        values = fixture()
        self.assertTrue(backend.validate_saved_settings(values[2])['clock_checked'])
        values[2]['scene']['robot']['actuators']['z1_motor1']['stiffness'] = 100.
        with self.assertRaises(ValueError):
            backend.validate_saved_settings(values[2])
        values = fixture()
        values[1]['empirical_normalization'] = True
        with self.assertRaises(ValueError):
            backend.validate_checkpoint(*values)

    def test_diagnostic_wrapper_is_not_a_visual_or_hardware_deployment(self):
        wrapper = (ROOT / 'scripts/play_vd19_mujoco_truth.py').read_text()
        self.assertIn('main(version=19)', wrapper)
        self.assertIn('envs/crack_vision/bin/python',
                      (ROOT / 'scripts/play_vd19_mujoco_truth.sh').read_text())
        self.assertFalse((ROOT / 'scripts/deploy_vd19_vision.sh').exists())


if __name__ == '__main__':
    unittest.main()

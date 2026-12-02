"""VD22 gait geometry, provenance and separation from earlier default actors."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import play_vd12_mujoco as runner
import vd14_mujoco_contract as vd14
import vd22_mujoco_gait as gait


class VD22Gait(unittest.TestCase):
    def test_hold_moves_with_base_horizontal_heading_not_world_path(self):
        base = np.array((2., 3., .52))
        yaw = .8
        q = gait.shared.quaternion_from_euler_xyz(.1, -.07, yaw)
        start = np.array((1.3, 2.8, .9))
        pose, target, blend = gait.hold_command(base, q, start, q, 3.)
        rotation = gait.shared.quaternion_matrix(q)
        np.testing.assert_allclose(target[:2], base[:2] - .95 * np.array((math.cos(yaw), math.sin(yaw))))
        np.testing.assert_allclose(base + rotation @ pose[:3], target)
        axis_z = (rotation @ gait.shared.quaternion_matrix(pose[3:]))[2, 0]
        self.assertAlmostEqual(target[2] - .028 * math.sqrt(1 - axis_z**2) - max(1.1 * axis_z, 0.), .035)
        self.assertEqual(blend, 1.)

    def test_startup_anchors_world_tcp_then_blends_to_hold(self):
        base = np.array((.2, .1, .51))
        q = gait.shared.quaternion_from_euler_xyz(.02, .1, .25)
        start = np.array((.6, .2, .95))
        pose, zero, blend = gait.hold_command(base, q, start, q, 0.)
        np.testing.assert_allclose(zero, start)
        np.testing.assert_allclose(pose[3:], (1., 0., 0., 0.), atol=1e-12)
        self.assertEqual(blend, 0.)
        _, halfway, blend = gait.hold_command(base, q, start, q, 1.)
        _, end, _ = gait.hold_command(base, q, start, q, 2.)
        np.testing.assert_allclose(halfway, (end + start) / 2)
        self.assertEqual(blend, .5)

    def test_gait_checkpoint_checks_stage_while_vd14_default_is_unchanged(self):
        profile = dict(version=1)
        mount = gait.evaluation.mount.mount_profile()
        stage = dict(version=2, stage='gait', modes=['hold','move','seam'], probabilities=[1.,0.,0.],
                     hold_rim_clearance_m=.035, forward_speed_mps=.2, max_curvature_per_m=0.,
                     seam_standoff_m=.95, standing_env_fraction=.2)
        saved = dict(vd22_stage_profile=deepcopy(stage), vd13_mount_profile=mount, vd12_geometry_profile=profile)
        agent = dict(experiment_name=gait.EXPERIMENT, empirical_normalization=False, clip_actions=None,
                     policy=dict(activation='elu', actor_hidden_dims=[512,256,128]))
        ckpt = dict(training_experiment_name=gait.EXPERIMENT, iter=2000, vd12_geometry_profile=profile,
                    vd13_mount_profile=mount, vd22_stage_profile=stage, vd22_source_checkpoint={'source': 'VD20'},
                    vd5_curriculum_state=dict(version=1, startup_profile=gait.evaluation.STARTUP_PROFILE,
                        ground_blend=1., ground_transition_steps=0, seam_trailing_distance_m=.95,
                        common_curriculum=dict(curve_level=0.)))
        gait.validate_checkpoint(ckpt, agent, saved, profile)
        for change in (dict(stage='arm'), dict(hold_rim_clearance_m=.005), dict(max_curvature_per_m=.5)):
            wrong_stage = dict(stage, **change)
            with self.assertRaises(ValueError):
                gait.validate_checkpoint(dict(ckpt, vd22_stage_profile=wrong_stage), agent,
                                         dict(saved, vd22_stage_profile=wrong_stage), profile)
        self.assertEqual(runner.parse([], version=14).checkpoint, vd14.DEFAULT_CHECKPOINT)
        self.assertEqual(runner.parse(['--checkpoint', 'model_2000.pt'], version=22).checkpoint, Path('model_2000.pt'))


if __name__ == '__main__':
    unittest.main()

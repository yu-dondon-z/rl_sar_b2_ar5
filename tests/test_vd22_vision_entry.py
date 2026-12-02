from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import deploy_vd12_vision
import vd22_visual_contract


def test_vd22_visual_runner_defaults_to_continuous_rendered_pair():
    args = deploy_vd12_vision.parse([], version=22)
    assert args.checkpoint == vd22_visual_contract.DEFAULT_CHECKPOINT
    assert args.duration == 0.0
    assert args.speed == 0.2
    assert args.curvature == 0.50
    assert args.viewer
    assert args.vision_window
    assert args.motion_compensation == 'leg_imu'


def test_random_road_curvature():
    import numpy as np
    from vd1_mujoco_scene import vd22_tape_profile
    pts, profile = vd22_tape_profile(.50, 42)
    np.testing.assert_array_equal(pts, vd22_tape_profile(.50, 42)[0])
    assert not np.array_equal(pts, vd22_tape_profile(.50, 43)[0])
    peaks = np.array(profile['peak_abs_curvatures_per_m'])
    assert np.all((.20 <= peaks) & (peaks <= .50)) and peaks.max() > .40
    np.testing.assert_allclose(peaks, np.random.default_rng(42).uniform(.20, .50, 4))
    assert np.all(pts[:2, 1] == 0) and pts[1, 0] == 2 and pts[-1, 1] == 0
    assert np.max(np.abs(pts[:, 1])) < 3
    x, y = pts[1:].T
    slope = np.gradient(y, x)
    curvature = abs(np.gradient(slope, x)) / (1 + slope**2)**1.5
    np.testing.assert_allclose(curvature[:-1].reshape(4, -1).max(axis=1), peaks, rtol=1e-4)


def test_vd22_visual_contract_is_only_the_rear_fov_track_stage():
    assert vd22_visual_contract.TRACK_PROFILE['stage'] == 'track'
    assert vd22_visual_contract.TRACK_PROFILE['rear_geometry'] == 'measured_d435i_visible_arc_v1'
    assert vd22_visual_contract.TRACK_PROFILE['probabilities'] == [0.0, 0.0, 1.0]

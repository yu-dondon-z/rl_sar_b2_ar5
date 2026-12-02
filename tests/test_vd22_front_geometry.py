import sys
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/vision'),str(ROOT/'deployment/vd22_real')]
from front_geometry import BoardVisualController,metadata_with_imu
from vd5_visual_control import VD5VisualController


class IndependentFront(unittest.TestCase):
    def test_prior_imu_and_distinct_plane(self):
        meta=metadata_with_imu(dict(capture_timestamp=10.),[0,0,-1],9.95,.55)
        c=object.__new__(BoardVisualController)
        np.testing.assert_allclose(c._front_projection_plane(meta,np.array([0,.2,.98,.7])),[0,0,1,.55])
        self.assertEqual(meta['capture_timestamp'],10.)
        with self.assertRaises(ValueError):
            object.__new__(VD5VisualController)._front_projection_plane(meta,np.array([0,.2,.98,.7]))

    def test_missing_or_stale_imu_never_uses_rear_as_fallback(self):
        for stamp in (9.,10.1,float('nan')):
            with self.assertRaises(ValueError):
                metadata_with_imu(dict(capture_timestamp=10.),[0,0,-1],stamp,.55)


if __name__=='__main__':unittest.main()

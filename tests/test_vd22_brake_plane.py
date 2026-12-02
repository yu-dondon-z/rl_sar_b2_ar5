import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from vd22_lifecycle import transported_brake_plane


class BrakePlaneTest(unittest.TestCase):
    def test_relative_transport_and_original_capture_expiry(self):
        # Rise 3 cm and rotate about Y: the local plane stays fixed.
        r=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
        pose=lambda t: (np.eye(3),np.zeros(3)) if t==1. else (r,np.array([0.,0.,.03]))
        clock=[1.1,10.1]
        rear=dict(capture_sim_time_s=1.,capture_timestamp=10.,ground_plane_b=[0,0,1,.5])
        plane=transported_brake_plane(SimpleNamespace(pose_at=pose),rear,
                                     lambda:clock[0],lambda:clock[1],.5)
        np.testing.assert_allclose(plane(),[-1,0,0,.53])
        for times in ([1.6,10.1],[1.1,10.6],[.99,10.1],[1.1,9.99]):
            clock[:]=times
            self.assertIsNone(plane())

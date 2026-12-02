"""Model-only lower-bound checks; no motor/simulator transport."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'deployment/vd22_real'), str(ROOT/'scripts'),
               str(ROOT/'scripts/vision')]
from live_geometry import primitive_projection, tube_primitive_lower_bound


class PrimitiveTests(unittest.TestCase):
    def bound(self, displacement, kind, half):
        center=np.asarray(displacement, dtype=float)
        axis=np.array([0.,0.,1.])
        points=center+np.linspace(-.55,.55,111)[:,None]*axis
        return tube_primitive_lower_bound(center,axis,.028,1.1,points,
                                         np.zeros(3),np.eye(3),kind,np.array(half))

    def test_parallel_cylinders_and_rotated_radial_direction(self):
        for angle in np.linspace(0,2*np.pi,17):
            for gap in [-.003,0.,.004,.006,.02]:
                d=.028+.02+gap
                bound=self.bound([d*np.cos(angle),d*np.sin(angle),0.], 'cylinder',[.02,.02,.058])
                self.assertLessEqual(bound,max(0.,gap)+1e-10)
                if gap>0:self.assertAlmostEqual(bound,gap,places=7)
                if gap<.005:self.assertLess(bound,.005)

    def test_cap_sphere_and_box_separation(self):
        for kind,half in [('cylinder',[.02,.02,.058]),('sphere',[.02]*3),('box',[.02,.03,.058])]:
            for gap in [0.,.004,.006,.03]:
                bound=self.bound([0.,0.,.55+half[2]+gap],kind,half)
                self.assertLessEqual(bound,gap+1e-10)
                self.assertAlmostEqual(bound,gap,places=7)

    def test_primitive_projection_keeps_round_surface(self):
        p=np.array([[.02,.02,0.],[0,0,.1],[0,0,0.]])
        out=primitive_projection(p,'cylinder',np.array([.02,.02,.058]))
        np.testing.assert_allclose(out[0],[.02/np.sqrt(2),.02/np.sqrt(2),0.])
        np.testing.assert_allclose(out[1],[0,0,.058])
        np.testing.assert_array_equal(out[2],[0,0,0])


if __name__=='__main__':unittest.main()

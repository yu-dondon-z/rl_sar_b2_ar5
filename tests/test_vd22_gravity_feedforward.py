"""Gravity feedforward is the gradient of the arm potential energy (sign + magnitude)."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'deployment/vd22_real')]
from gravity_feedforward import ArmChain, G

# The arm link inertials are identical across URDF variants; resolve whichever
# is present (dev source tree vs packaged bundle).
URDF = next((p for p in (
    ROOT / 'src/rl_sar_zoo/b2_z1_no_gun_description/urdf/b2_z1_no_gun_description.urdf',
    ROOT / 'deployment/vd22_real/model/robot.urdf',
    ROOT / 'model/robot.urdf',
) if p.exists()), None)
ARM_LINKS = ('link01', 'link02', 'link03', 'link04', 'link05', 'link06')


def potential_energy(chain, q, gun_mass, gun_com):
    """U = sum m_i g z_i over the six arm links and the gun, level base."""
    T = chain.forward(q)
    u = 0.0
    for name in ARM_LINKS:
        link = chain.links[name]
        z = (T[name] @ np.r_[link['com'], 1.0])[2]
        u += link['mass'] * G * z
    z_gun = (T['link06'] @ np.r_[gun_com, 1.0])[2]
    u += gun_mass * G * z_gun
    return u


class GravityFeedforwardTests(unittest.TestCase):
    def setUp(self):
        if URDF is None:
            self.skipTest('no arm URDF available in this tree')
        self.chain = ArmChain(URDF)

    def test_forward_link06_at_zero(self):
        # At q=0 every origin is a pure translation along the chain.
        p = self.chain.forward(np.zeros(6))['link06'][:3, 3]
        # 0.0585 + 0.045 = 0.1035 z; -0.35 + 0.218 + 0.07 + 0.0492 = -0.0128 x.
        self.assertTrue(np.allclose(p, [-0.0128, 0.0, 0.1605], atol=1e-9), p)

    def test_gravity_is_potential_gradient(self):
        # tau_ff must equal +dU/dq: this pins both the sign and the magnitude.
        q = np.array([0.3, 1.2, -1.4, 0.4, -0.2, 0.6])
        gun_mass, gun_com = 2.93, (0.275, 0.0, 0.10)
        tau = self.chain.gravity_torque(q, gun_mass, gun_com)
        grad = np.zeros(6)
        eps = 1e-6
        for i in range(6):
            qp, qm = q.copy(), q.copy()
            qp[i] += eps
            qm[i] -= eps
            grad[i] = (potential_energy(self.chain, qp, gun_mass, gun_com)
                       - potential_energy(self.chain, qm, gun_mass, gun_com)) / (2 * eps)
        self.assertTrue(np.allclose(tau, grad, atol=1e-5, rtol=1e-5),
                        f'tau={tau}\ngrad={grad}')

    def test_first_joint_has_no_gravity_torque(self):
        # Joint1 is the base yaw: its axis stays vertical on a level base, so
        # gravity produces no torque about it regardless of the other joints.
        q = np.array([0.4, 0.9, -1.2, 0.5, 0.3, 0.7])
        tau = self.chain.gravity_torque(q, gun_mass_kg=2.93)
        self.assertAlmostEqual(tau[0], 0.0, places=8)

    def test_gun_reaches_horizontal_axis_joints(self):
        # A gun fixed to link06 loads every joint with a horizontal axis.
        q = np.array([0.2, 0.9, -1.0, 0.3, 0.1, 0.0])
        no_gun = self.chain.gravity_torque(q, gun_mass_kg=0.0)
        with_gun = self.chain.gravity_torque(q, gun_mass_kg=2.93)
        for i in (1, 2, 3, 5):  # joint2, joint3, joint4, joint6
            self.assertGreater(abs(with_gun[i]), abs(no_gun[i]), f'joint{i+1}')

    def test_gun_increases_elbow_torque(self):
        q = np.array([0.0, 0.9, -1.0, 0.3, 0.0, 0.0])
        no_gun = self.chain.gravity_torque(q, gun_mass_kg=0.0)
        with_gun = self.chain.gravity_torque(q, gun_mass_kg=2.93)
        self.assertGreater(abs(with_gun[2]), abs(no_gun[2]))


if __name__ == '__main__':
    unittest.main()

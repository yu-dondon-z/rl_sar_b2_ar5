"""Gravity feedforward torque for the Z1 arm + gun, from the URDF inertial model.

Pure offline computation: no SDK, no controller, no robot IO. The feedforward is

    tau_ff[j] = sum_i  [ axis_j_w x (p_COM_i - p_joint_j) ] . (-m_i * g)

computed in the arm-base frame with g = (0, 0, -9.81). This is the torque the
motor must output to hold the static load, so a gravity-compensated PD can run
with the position error -> 0 instead of drooping to generate that torque.

Only the six revolute arm joints (joint1..joint6) are modelled. link00 is the
fixed arm base; its mass is carried by the mount, not by any arm joint.

The gun is a configurable point mass on link06. Its COM and mass MUST be
measured (print-fixture thickness, actual clamp/tube transform are not yet
measured); the defaults here are placeholders, not a field calibration.
"""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

G = 9.81

# Gun load defaults (PLACEHOLDERS — measure before hardware use).
# clamp centre in link06 (vd13 mount), and a uniform-tube COM ~0.2 m forward of
# the clamp toward the tip. Replace with the measured clamp/tube geometry.
GUN_MASS_KG = 2.93
GUN_COM_LINK06_M = (0.275, 0.0, 0.10)

# Arm joint names in kinematic order; revolute axes come from the URDF.
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rpy_matrix(rpy):
    # URDF fixed-axis convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _joint_rotation(axis, q):
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    k = _skew(axis)
    return np.eye(3) + np.sin(q) * k + (1.0 - np.cos(q)) * (k @ k)


def _homogeneous(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class ArmChain:
    """Kinematic chain for the six arm joints, parsed from a URDF."""

    def __init__(self, urdf_path):
        root = ET.parse(str(urdf_path)).getroot()
        links = {}
        for link in root.findall("link"):
            name = link.get("name")
            inertial = link.find("inertial")
            mass = com = None
            if inertial is not None:
                m = inertial.find("mass")
                o = inertial.find("origin")
                if m is not None and o is not None:
                    mass = float(m.get("value"))
                    com = np.array([float(v) for v in o.get("xyz").split()])
            links[name] = dict(mass=mass, com=com)

        joints = {}
        for joint in root.findall("joint"):
            if joint.get("type") != "revolute":
                continue
            name = joint.get("name")
            origin = joint.find("origin")
            axis = joint.find("axis")
            xyz = [float(v) for v in origin.get("xyz").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            axis_xyz = np.array([float(v) for v in axis.get("xyz").split()])
            joints[name] = dict(parent=joint.find("parent").get("link"),
                                child=joint.find("child").get("link"),
                                xyz=np.array(xyz), rpy=rpy, axis=axis_xyz)

        for name in ARM_JOINTS:
            if name not in joints:
                raise ValueError(f"arm joint {name} not found in {urdf_path}")
        self.joints = joints
        self.links = links

    def forward(self, q):
        """World transforms of every link for arm joints q (rad), arm base = identity."""
        q = np.asarray(q, dtype=float)
        if q.shape != (6,):
            raise ValueError("expected six arm joint angles")
        # Arm base link is link00; the mount joint (B2 body -> link00) is fixed here.
        T = {"link00": np.eye(4)}
        for i, name in enumerate(ARM_JOINTS):
            j = self.joints[name]
            Tp = T[j["parent"]]
            To = _homogeneous(_rpy_matrix(j["rpy"]), j["xyz"])
            T[j["child"]] = Tp @ To @ np.block([
                [_joint_rotation(j["axis"], q[i]), np.zeros((3, 1))],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ])
        return T

    def gravity_torque(self, q, gun_mass_kg=GUN_MASS_KG, gun_com_link06_m=GUN_COM_LINK06_M):
        """Feedforward torque tau_ff[6] to hold q against gravity (level base).

        tau_ff = +dU/dq, with U = sum m_i g z_i (COM heights). This is the torque
        the motor must output so the PD does not have to droop to hold the load;
        it equals the negative of the generalized gravity force.
        """
        T = self.forward(q)
        g_up = np.array([0.0, 0.0, G])

        # Downstream mass per link: real link masses plus the gun on link06.
        masses = {}
        for name, link in self.links.items():
            if link["mass"] is not None and link["com"] is not None:
                masses[name] = (link["mass"], np.asarray(link["com"]))
        masses["gun"] = (float(gun_mass_kg), np.asarray(gun_com_link06_m, dtype=float))

        # The gun is fixed to link06, which is downstream of every arm joint.
        tau = np.zeros(6)
        for i, name in enumerate(ARM_JOINTS):
            j = self.joints[name]
            Tp = T[j["parent"]]
            axis_w = (Tp[:3, :3] @ j["axis"])
            axis_w = axis_w / (np.linalg.norm(axis_w) + 1e-12)
            p_joint_w = (Tp @ np.r_[j["xyz"], 1.0])[:3]
            downstream = self._downstream(j["child"])
            downstream.add("gun")
            for dname in downstream:
                if dname not in masses:
                    continue
                m, com = masses[dname]
                Td = T[dname] if dname != "gun" else T["link06"]
                p_com_w = (Td @ np.r_[com, 1.0])[:3]
                tau[i] += float(np.dot(np.cross(axis_w, p_com_w - p_joint_w), g_up * m))
        return tau

    def _downstream(self, child):
        out = {child}
        changed = True
        while changed:
            changed = False
            for name, j in self.joints.items():
                if j["parent"] in out and j["child"] not in out:
                    out.add(j["child"])
                    changed = True
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--q", type=float, nargs=6, required=True,
                        help="six arm joint angles in radians")
    parser.add_argument("--gun-mass", type=float, default=GUN_MASS_KG)
    parser.add_argument("--gun-com", type=float, nargs=3, default=GUN_COM_LINK06_M)
    args = parser.parse_args()

    chain = ArmChain(args.urdf)
    tau = chain.gravity_torque(args.q, args.gun_mass, args.gun_com)
    print(json.dumps(dict(
        q_rad=list(args.q),
        gravity_feedforward_torque_nm=[round(float(v), 4) for v in tau],
        gun_mass_kg=args.gun_mass, gun_com_link06_m=list(args.gun_com),
        note="level-base estimate; gun COM/mass are placeholders until measured",
    ), indent=2))


if __name__ == "__main__":
    main()

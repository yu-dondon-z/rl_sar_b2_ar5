"""Offline kinematic clearance lower bounds for the VD22 tube (no robot I/O)."""
import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vd1_mujoco_scene import validate_vd13_model


class Sweep:
    def __init__(self, scene):
        m = self.m = mujoco.MjModel.from_xml_path(str(scene))
        validate_vd13_model(m)
        m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_NATIVECCD
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("vd1_default").id)
        self.g = m.geom("link06_collision_0").id
        self.ids = [i for i in range(m.ngeom) if m.geom_bodyid[i] and
                    (m.geom_contype[i] or (m.geom(i).name or "").startswith("link0")
                     and (m.geom(i).name or "").endswith("_visual_0")) and i != self.g]
        self.box = m.geom_aabb[self.ids]
        self.s = np.linspace(-.55, .55, 111)
        # Each 10 mm axial slice fits inside this ball centered on the axis.
        self.r = np.hypot(.028, .005)
        self.arm = [m.joint(f'joint{i}').qposadr[0] for i in range(1, 7)]
        # VD22 visual runner overwrites the legacy keyframe before play.
        self.work = np.array([0., .66647356, -1.25178768, .88531411, 0., 0.])

    def report(self, arm):
        d = self.d
        d.qpos[self.arm] = arm
        mujoco.mj_forward(self.m, d)
        centers = d.geom_xpos[self.g] + self.s[:, None]*d.geom_xmat[self.g].reshape(3, 3)[:, 2]
        local = np.einsum('ijk,ikl->ijl', centers[None,:,:]-d.geom_xpos[self.ids,None,:],
                          d.geom_xmat[self.ids].reshape(-1,3,3))
        excess = abs(local-self.box[:,None,:3])-self.box[:,None,3:]
        lower = np.linalg.norm(np.maximum(excess, 0.), axis=2).min(axis=1)-self.r
        i = lower.argmin()
        actual = min(mujoco.mj_geomDistance(self.m, d, self.g, j, .12, None) for j in self.ids)
        return float(lower[i]), self.m.geom(self.ids[i]).name, float(centers[:,2].min()-self.r), actual


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene', type=Path)
    p.add_argument('--park', nargs=6, type=float, default=[0., .30, -.30, 0., 0., 0.])
    args = p.parse_args()
    a = Sweep(args.scene)
    joints = [a.m.joint(f'{leg}_{j}_joint').qposadr[0] for leg in ('FL','FR','RL','RR')
              for j in ('hip','thigh','calf')]
    stand = a.d.qpos[joints].copy()
    prone = np.array([.294,1.214,-2.803,-.285,1.212,-2.804,
                      .286,1.211,-2.790,-.289,1.212,-2.800])
    for phase in ('rise','deploy','stow','lower'):
        rows = []
        for t in np.linspace(0,1,201):
            blend = t if phase in ('rise','deploy') else 1-t
            leg = blend if phase in ('rise','lower') else 1.
            arm = blend if phase in ('deploy','stow') else 0.
            a.d.qpos[2] = .115 + leg*(.5-.115)
            a.d.qpos[joints] = prone + leg*(stand-prone)
            rows.append(a.report(np.array(args.park)*(1-arm)+arm*a.work))
        nearest = min(rows, key=lambda row: row[0])
        floor = min(row[2] for row in rows)
        native = min(row[3] for row in rows)
        print(f'{phase}: body bound >= {nearest[0]:.4f} m ({nearest[1]}), native distance {native:.4f} m, floor >= {floor:.4f} m')
        if not np.all(np.isfinite([floor,nearest[0],native])) or min(floor,nearest[0],native) <= 0:
            raise SystemExit('No positive clearance certificate')

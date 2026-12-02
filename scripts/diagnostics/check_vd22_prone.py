"""Check the mounted tube in a stationary prone pose using a VD22 tape-scene MJCF."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vd1_mujoco_scene import validate_vd13_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--arm-rad", type=float, nargs=6,
                        default=[-.0244, 0., 0., -.15133, .02182, -.05431],
                        help="Actual joint1 through joint6. Default is the historical prone fixture.")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    validate_vd13_model(model)
    # Only this offline distance-query model: legacy libccd on MuJoCo 3.2.3
    # can return spurious negative cylinder distances with a large distmax.
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_NATIVECCD
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("vd1_default").id)
    # The legacy get-up diagnostic's measured prone leg angles.
    for leg, angles in zip(("FL", "FR", "RL", "RR"), (
            (.294, 1.214, -2.803), (-.285, 1.212, -2.804),
            (.286, 1.211, -2.790), (-.289, 1.212, -2.800))):
        for joint, angle in zip(("hip", "thigh", "calf"), angles):
            data.joint(f"{leg}_{joint}_joint").qpos[:] = angle
    if not np.isfinite(args.arm_rad).all():
        parser.error("arm angles must be finite")
    for num, angle in enumerate(args.arm_rad, 1):
        data.joint(f"joint{num}").qpos[:] = angle
    tube = model.geom("link06_collision_0").id
    plane = model.geom("tape_ground_contact").id
    parts = [i for i in range(model.ngeom) if model.geom_contype[i] == 2 and i != tube]

    def distance(a, b):
        return float(mujoco.mj_geomDistance(model, data, a, b, 5., None))

    data.qpos[2] = 0.
    mujoco.mj_forward(model, data)
    data.qpos[2] = -min(distance(i, plane) for i in parts)
    mujoco.mj_forward(model, data)
    gaps = {model.geom(i).name: distance(i, tube) for i in [plane, *parts]}
    print(json.dumps(dict(arm_rad=args.arm_rad, base_height_m=float(data.qpos[2]),
                          signed_clearances_m=gaps), indent=2))
    return 0 if all(np.isfinite(g) and g > 0 for g in gaps.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

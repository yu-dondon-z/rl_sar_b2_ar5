"""Replay historical Y preparation with the mount75 tube. No robot transport.

This is a kinematic compatibility check, not a motion controller or release gate.
Ground heights assume a level base; mesh distances are model-only quantities.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vd1_mujoco_scene import validate_vd13_model

ARM = [8, 13, 14, 15, 16, 17]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--start-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.history, 'rt') as source:
        records = [json.loads(line) for line in source]
    preparing = [r for r in records if r.get('state') == 'arm_prepare']
    first = preparing[0]
    ready = next(r for r in records if r.get('state') == 'ready'
                 and r['monotonic'] > first['monotonic'])
    target = np.asarray(ready['target_q'])[ARM]
    origin = np.asarray(first['target_q'])[ARM]
    replay_errors = []
    for r in preparing:
        u = np.clip((r['monotonic']-first['monotonic'])/6., 0., 1.)
        expected = origin+(target-origin)*u*u*(3-2*u)
        replay_errors.append(float(np.max(abs(expected-np.asarray(r['target_q'])[ARM]))))
    start = np.asarray(json.loads(args.start_summary.read_text())['last_q_rad'])
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    validate_vd13_model(model)
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_NATIVECCD
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('vd1_default').id)
    for leg in ('FL', 'FR', 'RL', 'RR'):
        for name, q in zip(('hip', 'thigh', 'calf'), (0., .8, -1.5)):
            data.joint(f'{leg}_{name}_joint').qpos[:] = q
    tube = model.geom('link06_collision_0').id
    if model.geom_type[tube] != mujoco.mjtGeom.mjGEOM_CYLINDER:
        raise ValueError('expected cylinder tube geometry')
    radius, half_length = model.geom_size[tube, :2]
    indices = [model.joint(f'joint{i}').qposadr[0] for i in range(1, 7)]
    bounds = model.jnt_range[[model.joint(f'joint{i}').id for i in range(1, 7)]]

    def geometry(q):
        data.qpos[2] = 0.  # Report relative to a level base, not measured world height.
        data.qpos[3:7] = [1., 0., 0., 0.]
        data.qpos[indices] = q
        mujoco.mj_forward(model, data)
        axis = data.geom_xmat[tube].reshape(3, 3)[:, 2]
        center = data.geom_xpos[tube]
        lowest = center[2] - half_length * abs(axis[2]) - radius * np.sqrt(max(0., 1-axis[2]**2))
        return dict(q_rad=list(map(float, q)), lowest_tube_z_relative_base_m=float(lowest),
                    required_level_base_height_m=float(-lowest),
                    floor_gap_at_assumed_base_055_m=float(.55+lowest),
                    tube_center_relative_base_m=center.tolist(), tube_axis=axis.tolist())

    phases = {}
    for label, origin in [('historical_start', np.asarray(first['target_q'])[ARM]),
                          ('recorded_20261121_start', start)]:
        rows = []
        for u in np.linspace(0., 1., 601):
            s = u*u*(3-2*u)
            row = geometry(origin+(target-origin)*s)
            row['time_s'] = float(6*u)
            rows.append(row)
        phases[label] = dict(start=rows[0], end=rows[-1],
                            worst_floor=min(rows, key=lambda r:r['lowest_tube_z_relative_base_m']),
                            peak_reference_speed_rad_s=(1.5*abs(target-origin)/6).tolist())
    result = dict(hardware_motion_approved=False, robot_io=False,
                  scope='kinematic cylinder floor check; not collision/dynamics certification',
                  history=str(args.history), scene=str(args.scene),
                  scene_sha256=hashlib.sha256(args.scene.read_bytes()).hexdigest(),
                  historical_prepare_samples=len(preparing),
                  historical_interpolation_max_error_rad=max(replay_errors),
                  historical_prepare_modes=sorted(set(r['z1_mode'] for r in preparing)),
                  historical_duration_s=ready['monotonic']-first['monotonic'],
                  historical_ready_max_arm_error_rad=float(np.max(abs(np.asarray(ready['q'])[ARM]-target))),
                  historical_target_rad=target.tolist(),
                  start_model_limit_violation_rad=np.maximum(bounds[:,0]-start, np.maximum(start-bounds[:,1], 0)).tolist(),
                  phases=phases,
                  limitations=['start is retained 20261121 feedback, not current live pose',
                               'printed fixture dimensions are not field calibrated',
                               'floor is assumed horizontal; base height is not measured',
                               'no body collision or load/dynamics acceptance'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

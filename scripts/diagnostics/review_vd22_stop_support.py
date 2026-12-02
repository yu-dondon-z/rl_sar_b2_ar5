"""Compare logged braking/stance transitions; no simulation or robot I/O."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def review(run):
    def read(name):
        with (run / name).open() as f:
            return list(csv.DictReader(f))

    motion = read('transition_motion.csv')
    support = read('stop_support.csv')
    result = {'run': run.name}
    for phase in ('braking', 'return_stand'):
        pitch = np.array([float(r['base_pitch_deg']) for r in motion if r['phase'] == phase])
        rows = [r for r in support if r['phase'] == phase]
        if not rows or not pitch.size:
            continue
        loads = np.array([[float(r[k]) for k in ('FL_N','FR_N','RL_N','RR_N')] for r in rows])
        front, rear = loads[:, :2].sum(axis=1), loads[:, 2:].sum(axis=1)
        result[phase] = dict(pitch_pp_deg=float(np.ptp(pitch)),
            front_pp_N=float(np.ptp(front)), rear_pp_N=float(np.ptp(rear)))
    a = [r for r in support if r['phase']=='braking']
    b = [r for r in support if r['phase']=='return_stand']
    if a and b:
        result['handoff_peak_motor_delta_Nm'] = max(abs(float(b[0][k])-float(a[-1][k]))
                                                     for k in b[0] if k.endswith('_Nm'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    print(json.dumps([review(run) for run in parser.parse_args().runs], indent=2))

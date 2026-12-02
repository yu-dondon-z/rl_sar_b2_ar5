"""Replay actor outputs through the native command builder. Never open robot IO."""
import ctypes as ct
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'python'))
from native_io import Command,library


def review():
    lib=library()
    preview=lib.vd22_preview_command
    preview.argtypes=[ct.POINTER(Command),ct.POINTER(ct.c_float),ct.POINTER(ct.c_double)]
    names=json.loads((ROOT/'profile.json').read_text())['joint_names']
    leg_idx=[names.index(f'{leg}_{joint}_joint') for leg in ('FR','FL','RR','RL')
             for joint in ('hip','thigh','calf')]
    arm_idx=[names.index('joint%d'%i) for i in range(1,7)]
    cmd=Command();cmd.mode=1;cmd.policy_blend=1.
    for i in leg_idx:
        cmd.leg_kp[i]=160.;cmd.leg_kd[i]=5.
    legs=(ct.c_float*12)();arm=(ct.c_double*6)()
    count=0
    with gzip.open(ROOT/'fixture/actor_targets.jsonl.gz','rt') as stream:
        for line in stream:
            q=np.asarray(json.loads(line),dtype=float)
            if q.shape!=(18,) or not np.isfinite(q).all():raise ValueError('invalid saved target')
            cmd.q[:]=q
            if preview(ct.byref(cmd),legs,arm):raise ValueError('native rejected target '+str(count))
            np.testing.assert_array_equal(legs,q[leg_idx].astype('float32'))
            np.testing.assert_array_equal(arm,q[arm_idx])
            count+=1
    if not count:raise ValueError('empty replay')
    for value in (float('nan'),100.):
        cmd.q[arm_idx[0]]=value
        if preview(ct.byref(cmd),legs,arm)==0:raise ValueError('invalid target accepted')
    return dict(target_frames=count,b2_slots=12,z1_slots=6,invalid_targets_rejected=2,robot_io=False)


if __name__=='__main__': print(json.dumps(review()))

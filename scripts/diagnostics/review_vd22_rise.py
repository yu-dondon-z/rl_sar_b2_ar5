"""Headless VD22 get-up only: measure TCP excursion relative to base (not base lift)."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import mujoco

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vd22_lifecycle import Lifecycle, legacy
from vd1_mujoco_contract import ACTOR_JOINT_NAMES, VD1MujocoAdapter
from vd1_mujoco_velocity_impulse import VelocityImpulseConstraints
from vd22_visual_contract import shared, validate_model


def run(scene):
    m=mujoco.MjModel.from_xml_path(str(scene))
    validate_model(m)
    d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,m.key('vd1_default').id)
    a=VD1MujocoAdapter(m,physx_implicit_position=True)
    c=VelocityImpulseConstraints(m,a.joint_ids18,a.velocity_limit18)
    life=Lifecycle(m,d,a,c,shared.default_position(),None,ACTOR_JOINT_NAMES)
    rows=[]
    sample=life.sample
    def record(phase):
        sample(phase)
        base=d.body('base_link')
        tcp=base.xmat.reshape(3,3).T@(d.site('tool_tcp').xpos-base.xpos)
        rows.append(np.r_[tcp,a.read_proprioception(d)['q'][legacy.ARM]])
    life.sample=record
    class ReachedStand(Exception): pass
    def display():
        if life.s.mode=='standing': raise ReachedStand()
    try: life.prepare(display)
    except ReachedStand: pass
    values=np.array(rows)
    return dict(stand_s=d.time,tcp_body_xyz_range_mm=(1000*np.ptp(values[:,:3],axis=0)).tolist(),
                arm_range_deg=np.degrees(np.ptp(values[:,3:],axis=0)).tolist(),
                min_floor_m=min(v['min_floor_m'] for v in life.stats.values()),
                min_body_m=min(v['min_body_m'] for v in life.stats.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    print(json.dumps(run(p.parse_args().scene),indent=2))

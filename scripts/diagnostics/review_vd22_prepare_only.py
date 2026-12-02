"""Offline replay of preparation references and model envelopes, no dynamics/IO."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'deployment/vd22_real'),str(ROOT/'deployment/vd2_real/python'),
              str(ROOT/'scripts'),str(ROOT/'scripts/vision')]
from control import ARM,JOINTS
from arm_preparation import ArmPreparation
from live_control import LiveControl
from live_geometry import AboveBaseClearance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--arm-summary',type=Path,required=True)
    p.add_argument('--leg-record',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    leg=json.loads(a.leg_record.read_text().splitlines()[-1])
    arm=json.loads(a.arm_summary.read_text())['last_q_rad']
    q=np.zeros(18)
    mapping=[3,0,9,6,4,1,10,7,-1,5,2,11,8,-1,-1,-1,-1,-1]
    for i,slot in enumerate(mapping):
        if slot>=0:q[i]=leg['q_sdk_order'][slot]
    q[ARM]=arm
    import xml.etree.ElementTree as ET
    tree=ET.parse(a.model)
    limits=np.array([[float(tree.find(f"./joint[@name='{name}']/limit").get(k))
                      for k in ('lower','upper')] for name in JOINTS])
    class Tool:
        def __init__(self):self.limits=limits[ARM]
        def align_reference(self,*_):raise AssertionError('visual servo forbidden')
    class Pipeline:
        preparation=ArmPreparation(Tool())
        def infer(self,*_):raise AssertionError('actor forbidden')
    guard=AboveBaseClearance(a.model,JOINTS)
    controller=LiveControl(Pipeline(),limits,guard,prepare_only=True)
    def sensor(q,now):
        return dict(q=q.copy(),qd=np.zeros(18),gyro_b=np.zeros(3),
                    gravity_b=np.array(leg['gravity_b']),b2_receipt=now,z1_receipt=now)
    controller.start_acquired(0.,sensor(q,0.))
    rows=[]
    for step in range(1,1501):
        now=step*.02
        row=sensor(controller.s.target,now)  # Ideal follow for geometry only.
        key='1' if controller.mode=='standing' else '2'
        controller.tick(now,row,key=key,visual={'valid':True})
        rows.append(dict(time=now,mode=controller.mode,**guard.last))
        if controller.mode=='staging_hold':break
    if controller.mode!='staging_hold':raise ValueError('staging was not reached')
    result=dict(robot_io=False,actor_calls=0,foot_force_input=False,
                simulation_type='ideal_reference_following_geometry_only_NOT_dynamics',
                arm_source=str(a.arm_summary),legs_source=str(a.leg_record),
                clocks_synchronized=False,note='Retained arm and leg poses from different captures; not a live pose certificate.',
                samples=len(rows),duration_s=rows[-1]['time'],phases=sorted(set(r['mode'] for r in rows)),
                minimum_base_plane_clearance_m=min(r['base_origin_plane_clearance_m'] for r in rows),
                minimum_body_lower_bound_m=min(r['body_lower_bound_m'] for r in rows),
                final_arm_rad=controller.s.target[ARM].tolist(),hardware_qualified=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Exercise the key/feedback arbiter with a saved MuJoCo manual session; no I/O to robot."""
import argparse
import json
import math
from pathlib import Path
from lifecycle import Phase, Supervisor


def replay(path, sample=None):
    record = json.loads(path.read_text())
    if record['tracking']['samples'] <= 0 or not record['rear_alignment']['current_frame_contributed']:
        raise ValueError('no measured tracking/alignment evidence')
    phases = ('prone', 'standing_up', 'standing', 'arm_prepare', 'rear_work_align',
              'tracking', 'braking', 'return_stand', 'arm_lower', 'lowering', 'idle')
    previous = -1
    for name in phases:
        r = record[name]
        if not (r['samples'] > 0 and all(math.isfinite(r[k]) for k in
                ('start_s','end_s','min_body_m','min_floor_m')) and
                previous <= r['start_s'] <= r['end_s'] and min(r['min_body_m'],r['min_floor_m']) > 0):
            raise ValueError('invalid simulation evidence: '+name)
        previous = r['end_s']
    def run(interruption):
        gate = Supervisor()
        gate.confirm_prone()
        def tick(expected, **flags):
            phase = gate.step(**dict({'feedback_ok':True,'clearance_ok':True}, **flags))
            if phase != expected or gate.allow_tracking_actor != (expected == Phase.TRACKING):
                raise ValueError('unexpected transition: '+str(phase))
            if sample is not None:
                observation, infer, check_target = sample
                outputs = []
                gate.dispatch(observation, infer, outputs.append)
                if len(outputs) != int(expected == Phase.TRACKING):
                    raise ValueError('tracking output at incorrect phase')
                for target in outputs:
                    check_target(target)
        tick(Phase.PRONE,key='2')
        tick(Phase.RISING,key='0')
        tick(Phase.STANDING,arrived=True)
        tick(Phase.ALIGNING,key='1')
        tick(Phase.ALIGNING,arrived=True,vision_ok=False)
        tick(Phase.READY,arrived=True,vision_ok=True)
        tick(Phase.READY,key='2',vision_ok=False)
        tick(Phase.TRACKING,key='2',vision_ok=True)
        if interruption in ('lost_feedback', 'clearance', 'emergency'):
            tick(Phase.FAULT, **{'lost_feedback':{'feedback_ok':False},
                                'clearance':{'clearance_ok':False},
                                'emergency':{'emergency':True}}[interruption])
            tick(Phase.FAULT,key='2',vision_ok=True)
            return
        tick(Phase.BRAKING,key='9' if interruption=='manual' else None,
             vision_ok=interruption=='manual')
        tick(Phase.BRAKING,key='2',vision_ok=True)
        tick(Phase.STOWING,arrived=True)
        tick(Phase.LOWERING,arrived=True)
        tick(Phase.PRONE,arrived=True)
    cases = ['manual','vision_loss','lost_feedback','clearance','emergency']
    for case in cases:
        run(case)
    return dict(robot_io=False, source='simulated lifecycle plus injected events',
                recorded_tracking_samples=record['tracking']['samples'], passed=cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record',nargs='?',type=Path,
                        default=Path(__file__).resolve().parent/'fixture/lifecycle.json')
    print(json.dumps(replay(parser.parse_args().record)))

"""Summarize read-only raw foot telemetry. Never infer a contact calibration."""
import argparse
import json
from pathlib import Path
import numpy as np


def review(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows)<20:
        raise ValueError('insufficient baseline samples')
    stamps=np.array([r['receipt'] for r in rows],dtype=float)
    feet=np.array([r['foot_counts_sdk_order'] for r in rows],dtype=float)
    estimates=np.array([r['foot_est_counts_sdk_order'] for r in rows],dtype=float)
    q=np.array([r['q_sdk_order'] for r in rows],dtype=float)
    dq=np.array([r['dq_sdk_order'] for r in rows],dtype=float)
    if (feet.shape!=(len(rows),4) or estimates.shape!=feet.shape or q.shape!=(len(rows),12)
            or dq.shape!=q.shape or not all(np.isfinite(v).all() for v in (stamps,feet,estimates,q,dq))
            or np.any(np.diff(stamps)<=0) or any(r['motor_commands_sent']!=0 for r in rows)):
        raise ValueError('invalid telemetry shape, clocks or command count')
    def stats(values):
        return dict(min=values.min(axis=0).tolist(),median=np.median(values,axis=0).tolist(),
                    max=values.max(axis=0).tolist(),std=values.std(axis=0).tolist(),
                    p01=np.quantile(values,.01,axis=0).tolist(),p99=np.quantile(values,.99,axis=0).tolist())
    return dict(source=str(Path(path).resolve()),samples=len(rows),duration_s=float(stamps[-1]-stamps[0]),
                maximum_receipt_gap_s=float(np.diff(stamps).max()),raw_counts=stats(feet),
                raw_estimated_counts=stats(estimates),joint_span_rad=np.ptp(q,axis=0).tolist(),
                maximum_reported_joint_speed_rad_s=float(abs(dq).max()),
                inferred_contact_mask=None,calibration_validated=False,newtons_per_count=None,
                raw_slot_to_physical_foot_verified=False,motor_commands_sent=0,
                note='Unlabelled stationary baseline only; no unloaded/loaded distinction or force calibration.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=review(args.record)
    encoded=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:args.output.write_text(encoded)
    print(encoded)

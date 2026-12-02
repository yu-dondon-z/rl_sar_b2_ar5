#!/usr/bin/env python3
"""Merge a read_supported_start PASSIVE capture with the vendor model check.

One evidence record for the Z1 takeover decision: the measured six-axis start
(q/dq/mode/error from read_supported_start.py) plus the vendor checkAngle /
jointProtect result for that same measured start. Never sends LOWCMD or opens
a second Z1 client.

Flow:
  1. read_supported_start.py --supported-passive-confirmed --bundle <bundle>
  2. takeover_evidence.py --summary <bundle-out>/summary.json --check-model <path>
"""
import argparse
import json
import math
import hashlib
import re
import subprocess
import sys
from pathlib import Path


def parse_check_model(stdout):
    """Parse check_z1_model's Eigen-formatted lines into structured rows."""
    results = []
    for line in stdout.splitlines():
        if not line.startswith('type='):
            continue
        head, _, delta_str = line.partition('delta=')
        _, _, protected_str = head.rpartition('protected_q=')
        type_match = re.search(r'type=(\d+)', head)
        range_match = re.search(r'actual_start_in_range=(\S+)', head)
        if type_match is None or range_match is None:
            raise ValueError('malformed vendor-model line: '+line)
        results.append(dict(
            type=int(type_match.group(1)),
            in_range=range_match.group(1),
            protected_q_rad=[float(x) for x in protected_str.split()],
            delta_rad=[float(x) for x in delta_str.split()],
        ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True,
                        help='summary.json produced by read_supported_start.py')
    parser.add_argument('--check-model', type=Path, default=Path(__file__).resolve().parent/'build/bin/check_z1_model',
                        help='path to the check_z1_model binary')
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text())
    if not summary.get('ok'):
        raise SystemExit(f'read_supported_start capture was not ok: {summary.get("error")}')
    q = summary.get('last_q_rad')
    if not isinstance(q,list) or len(q) != 6 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in q):
        raise SystemExit('summary.json has no last_q_rad; run read_supported_start.py first')

    proc = subprocess.run(
        [str(args.check_model.resolve()), *[repr(float(v)) for v in q]],
        capture_output=True, text=True, timeout=10)
    if proc.returncode != 0:
        raise SystemExit(f'check_z1_model failed ({proc.returncode}): {proc.stderr}')

    vendor = parse_check_model(proc.stdout)
    if not vendor:
        raise SystemExit(f'check_z1_model produced no parseable rows:\n{proc.stdout}')
    if (sorted(r['type'] for r in vendor) != [36,37,38] or
        any(r['in_range'] not in ('0','1') or len(r['protected_q_rad'])!=6 or len(r['delta_rad'])!=6
            or not all(math.isfinite(v) for v in r['protected_q_rad']+r['delta_rad']) for r in vendor)):
        raise SystemExit('incomplete or invalid vendor-model output')

    any_clamped = any(any(abs(d) > 1e-9 for d in r['delta_rad']) for r in vendor)
    max_clamp = max((max(abs(d) for d in r['delta_rad']) for r in vendor), default=0.0)

    result = dict(
        purpose='takeover_start_evidence',
        summary_path=str(args.summary.resolve()),
        summary_sha256=hashlib.sha256(args.summary.read_bytes()).hexdigest(),
        check_model_path=str(args.check_model.resolve()),
        check_model_sha256=hashlib.sha256(args.check_model.read_bytes()).hexdigest(),
        measured_start_q_rad=q,
        measured_max_speed_rad_s=summary.get('max_speed_rad_s'),
        measured_joint_span_rad=summary.get('joint_span_rad'),
        passive_handshake_sent=summary.get('passive_handshake_sent'),
        vendor_model=vendor,
        any_joint_clamped=any_clamped,
        max_joint_clamp_rad=max_clamp,
        robot_io=False,
        hardware_motion_approved=False,
        conclusion=('vendor jointProtect did not change the recorded start; live takeover not verified'
                    if not any_clamped else
                    'vendor jointProtect CLAMPS the recorded start '
                    f'(max |delta|={max_clamp:.6f} rad); a target jump is expected unless '
                    'the start is reconciled before acquire'),
    )
    print(json.dumps(result, indent=2, allow_nan=False))

    # Short on-site reading: which joint(s) are clamped, and by how much.
    for r in vendor:
        clamped = [j for j, d in enumerate(r['delta_rad']) if abs(d) > 1e-9]
        if clamped:
            print(f"[model {r['type']}] in_range={r['in_range']} "
                  f"clamped_joints={[j+1 for j in clamped]} "
                        f"delta_rad={[round(r['delta_rad'][j], 6) for j in clamped]}", flush=True, file=sys.stderr)


if __name__ == '__main__':
    main()

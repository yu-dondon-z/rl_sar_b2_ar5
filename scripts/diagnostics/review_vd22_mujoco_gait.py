#!/usr/bin/env python3
"""Score first-episode VD22 hold logs with Isaac's gait and touchdown metrics."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, '/home/dong/b2_z1_VD2/scripts/diagnostics')
from review_vd14_play import distribution, rotation_wxyz
from review_vd15_stage import read_trace, score
from review_vd22_stage import project_path


def report(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    profile = manifest.get('vd22_stage_profile', {})
    if (manifest.get('experiment') != 'b2_z1_vd22_staged_amp'
            or not ((profile.get('stage') == 'gait' and manifest.get('exercise') == 'hold')
                    or (profile.get('auto') == 'mid25' and manifest.get('exercise') in ('hold','move')))
            or manifest.get('simulation_only') is not True or manifest.get('robot_io') is not False):
        raise ValueError('Expected a local VD22 gait/hold trace')
    summary = json.loads((directory / 'summary.json').read_text())
    result = dict(directory=str(directory), checkpoint=manifest['checkpoint'], iteration=manifest['iteration'],
        checkpoint_sha256=manifest['checkpoint_sha256'], duration_s=summary['duration_s'],
        reason=summary['reason'], terminal=summary['terminal_event'],
        exercise=manifest['exercise'], scope='Single nominal first episode, geometric command, no vision or deployment acceptance')
    if summary['duration_s'] < 6.:
        return dict(result, insufficient_steady_window=True)
    trace = read_trace(directory)
    d = trace['data']
    if trace['simulator'] != 'mujoco':
        raise ValueError('Expected a phase-aligned MuJoCo trace')
    t = d['times']
    after = t >= 2. - 1e-9
    active = (t >= 3.) & (t <= t[-1] - 1.)
    progress, lateral, tangent = project_path(d['base'][:, :2], np.asarray(manifest['path_polyline_w'])[:, :2])
    normal = tangent[:, [1, 0]] * [-1., 1.]
    hp = sosfiltfilt(butter(3, 3., btype='highpass', fs=200., output='sos'), d['tcp'][after, :2], axis=0)
    normal_hp = (normal[after] * hp).sum(axis=1)[active[after]]
    # read_trace drops the final end-state sample to align forces to their solve state.
    with gzip.open(directory / 'physics_200hz.jsonl.gz', 'rt') as stream:
        tool_q = np.asarray([json.loads(line)['tcp_quaternion_wxyz'] for line in stream])[:-1]

    def yaw_abs(q, reference):
        heading = np.asarray([rotation_wxyz(x)[:2, 0] for x in q[active]])
        valid = np.linalg.norm(heading, axis=1) > .05
        first, second = reference[active][valid], heading[valid]
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        return distribution(np.abs(np.degrees(np.arctan2(cross, (first * second).sum(axis=1)))))

    motion = score(trace, float(t[-1]))
    return dict(result, along_path_speed_mps=float(np.diff(progress[active][[0, -1]])[0] / np.ptp(t[active])),
        base_cross_track_mm=distribution(lateral[active] * 1000.),
        base_path_yaw_error_abs_deg=yaw_abs(d['quat'], tangent),
        gun_path_yaw_error_abs_deg=yaw_abs(tool_q, -tangent), gun_axis_error_deg=motion['gun_axis_error_deg'],
        tcp_error_mm=motion['tcp_tracking_error_mm'],
        tcp_highpass_3hz_path_normal_rms_mm=float(np.sqrt(np.mean(normal_hp**2)) * 1000.),
        feet=motion['feet'], foot_impacts=motion['foot_impacts']['by_foot'],
        repeats=motion['total_repeats'], meaningful_landings=motion['total_meaningful_landings'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('play_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps([report(path) for path in args.play_dirs], indent=2, allow_nan=False))

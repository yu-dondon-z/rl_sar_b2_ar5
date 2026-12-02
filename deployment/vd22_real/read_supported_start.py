"""Explicit supported-load PASSIVE measurement. Not a receive-only operation."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supported-passive-confirmed',action='store_true',required=True)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--diagnose-stationary',action='store_true',
                        help='record q/dq consistency; never qualifies a motion start')
    args=parser.parse_args()
    if socket.gethostname()!='unitree-b2-pc4':raise RuntimeError('PC4 required')
    for port in (8071,8072):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            s.bind(('127.0.0.1',port))
    if subprocess.run(['pgrep','-x','z1_ctrl'],stdout=subprocess.DEVNULL).returncode==0:
        raise RuntimeError('existing controller preserved; refusing to start another')
    out=Path(tempfile.mkdtemp(prefix='vd22_supported_start_',dir='/home/unitree'))
    print(str(out),flush=True)
    sys.path.insert(0,str(args.bundle/'python'))
    from native_io import library,check,snapshot
    lib=library()
    rows=[];error=None;opened=False;process=None
    try:
        with (out/'controller.log').open('w') as log:
            process=subprocess.Popen(['./z1_ctrl'],cwd='/home/unitree/z1_controller/build',
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+6
            while True:
                if process.poll() is not None:raise RuntimeError('controller exited: '+str(process.returncode))
                lines=Path('/proc/net/udp').read_text().splitlines()[1:]
                if any(int(s.split()[1].split(':')[1],16)==8071 for s in lines):break
                if time.monotonic()>deadline:raise RuntimeError('controller did not bind 8071')
                time.sleep(.02)
            opened=True
            check(lib,lib.vd2_open(b'eth0',b'127.0.0.1',8071,8072))
            deadline=time.monotonic()+5;previous=0
            with (out/'samples.jsonl').open('w') as raw:
                while time.monotonic()<deadline:
                    state=snapshot(lib);now=time.monotonic()
                    if state.z1_time<=previous:
                        time.sleep(.004);continue
                    previous=state.z1_time
                    indices=(8,13,14,15,16,17)
                    q=[state.q[i] for i in indices];dq=[state.dq[i] for i in indices]
                    row=dict(receipt=state.z1_time,read_at=now,q=q,dq=dq,
                        tau=[state.tau[i] for i in indices],mode=int(state.z1_mode[0]),
                        error=list(state.z1_error),disconnected=list(state.z1_connected))
                    raw.write(json.dumps(row,allow_nan=False)+'\n');raw.flush()
                    if not all(math.isfinite(v) for v in q+dq) or not 0<=now-state.z1_time<.1:
                        raise RuntimeError('invalid or stale feedback')
                    if any(state.z1_connected) or any(v&63 for v in state.z1_error):
                        raise RuntimeError('Z1 motor fault/disconnection')
                    if args.diagnose_stationary:
                        if rows and max(abs(q[j]-rows[0]['q'][j]) for j in range(6))>.01:
                            raise RuntimeError('encoder changed over 0.01 rad; diagnostic aborted')
                        if max(map(abs,dq))>.20:
                            raise RuntimeError('reported speed over diagnostic bound; aborted')
                    elif max(map(abs,dq))>.05:
                        raise RuntimeError('arm is moving in PASSIVE; measurement aborted')
                    rows.append(row)
                    if len(rows)>=50 and rows[-1]['receipt']-rows[0]['receipt']>=1.:break
                if not rows or rows[-1]['receipt']-rows[0]['receipt']<1.:
                    raise RuntimeError('insufficient fresh stationary replies')
    except Exception as exc:error=str(exc)
    finally:
        if opened:lib.vd2_close()
        if process and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:process.wait(timeout=2)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        result=dict(ok=error is None,error=error,samples=len(rows),position_commands_sent=0,
            purpose='q_dq_consistency_only' if args.diagnose_stationary else 'stationary_start_capture',
            motion_start_approved=False,
            passive_handshake_sent=opened,controller_started_pid=process.pid if process else None,
            controller_exit=process.returncode if process else None,
            motor_sample_timestamp_known=False,output=str(out))
        if rows:
            result.update(last_q_rad=rows[-1]['q'],
                joint_span_rad=[max(r['q'][j] for r in rows)-min(r['q'][j] for r in rows) for j in range(6)],
                max_speed_rad_s=max(abs(v) for r in rows for v in r['dq']))
        (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print(json.dumps(result),flush=True)
    return 0 if error is None else 2


if __name__=='__main__':sys.exit(main())

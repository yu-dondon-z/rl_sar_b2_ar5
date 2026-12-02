"""Single-key path reference and desktop preview. No SDK or motor transport.

The recorded route is a simulation candidate, not a hardware-approved path.
"""
import argparse
import json
import math
from pathlib import Path
import time


class PathReference:
    def __init__(self,waypoints):
        self.points=[tuple(float(v) for v in q) for q in waypoints]
        if len(self.points)<2 or any(len(q)!=6 or not all(map(math.isfinite,q)) for q in self.points):
            raise ValueError('need finite six-joint waypoints')
        self.durations=[]
        for a,b in zip(self.points,self.points[1:]):
            delta=max(abs(y-x) for x,y in zip(a,b))
            # Quintic smoothstep extrema: h'=1.875, |h''|<5.774.
            # Nominal <=.02 rad/s and .04 rad/s². Clock ramp adds <=.04 rad/s².
            self.durations.append(max(2.,1.875*delta/.02,math.sqrt(5.774*delta/.04)))
        self.total=sum(self.durations)
        self.t=0.;self.rate=0.;self.fault=False;self.held=False;self.released=True

    def input(self,pressed):
        # Require a physical release before any new activation after an interruption.
        if not pressed:self.released=True
        elif self.released and not self.fault:self.held=True;self.released=False
        if not pressed:self.held=False

    def interrupt(self):
        self.held=False;self.released=False

    def advance(self,dt):
        if not math.isfinite(dt) or not 0<dt<=.10:
            self.fault=True;self.rate=0.;self.interrupt();return self.position()
        desired=1. if self.held and not self.fault and self.t<self.total else 0.
        previous=self.rate
        self.rate+=max(-2*dt,min(2*dt,desired-self.rate))
        self.t=min(self.total,self.t+.5*(previous+self.rate)*dt)
        if self.t>=self.total:self.rate=0.;self.held=False
        return self.position()

    def position(self):
        t=self.t
        for a,b,duration in zip(self.points,self.points[1:],self.durations):
            if t<=duration:
                u=max(0.,min(1.,t/duration));h=u**3*(10-15*u+6*u*u)
                return tuple(x+(y-x)*h for x,y in zip(a,b))
            t-=duration
        return self.points[-1]


def preview(path):
    import tkinter as tk
    record=json.loads(path.read_text())
    plan=PathReference(record['waypoints_rad'])
    root=tk.Tk();root.title('Z1 单键送枪 — 离线预览，无机器人连接')
    root.geometry('650x320')
    tk.Label(root,text='按住 1 推进预设轨迹；松开减速保持；再次按住继续',font=('',15)).pack(pady=12)
    tk.Label(root,text='这是参考轨迹预览，不控制机械臂。Esc／窗口失焦会停车。',fg='#a04000').pack()
    status=tk.StringVar();angles=tk.StringVar()
    tk.Label(root,textvariable=status,font=('',16)).pack(pady=20)
    tk.Label(root,textvariable=angles,font=('monospace',12)).pack()
    pressed=False;release_job=None;last=time.monotonic()
    def up(event=None):
        nonlocal pressed,release_job
        pressed=False;plan.input(False);release_job=None
    def key_up(event):
        nonlocal release_job
        if event.keysym=='1':
            # X11 repeat may deliver adjacent release/press; collapse only the
            # same event-loop repeat, not an arbitrary timeout.
            release_job=root.after_idle(up)
    def down(event):
        nonlocal pressed,release_job
        if event.keysym=='Escape':
            up();plan.interrupt();return
        if event.keysym!='1':return
        if release_job is not None:root.after_cancel(release_job);release_job=None
        if not pressed:pressed=True;plan.input(True)
    def focus_out(event):
        if release_job is not None:root.after_cancel(release_job)
        up();plan.interrupt()
    def tick():
        nonlocal last
        now=time.monotonic();q=plan.advance(now-last);last=now
        mode='FAULT：事件循环超时' if plan.fault else '到位' if plan.t>=plan.total else '运动' if plan.held else '减速' if plan.rate else '保持'
        status.set(f'{mode}    进度 {100*plan.t/plan.total:.1f}%')
        angles.set('关节参考／度\n'+'  '.join(f'{math.degrees(x):7.2f}' for x in q))
        root.after(20,tick)
    root.bind('<KeyPress>',down);root.bind('<KeyRelease>',key_up);root.bind('<FocusOut>',focus_out)
    root.after(20,tick);root.mainloop()


def self_test():
    points=[[0,.3,-.3,0,0,0],[0,1.5,-1.5,.55,0,0]]
    p=PathReference(points);start=p.position()
    for _ in range(100):p.advance(.02)
    assert p.position()==start
    p.input(True)
    for _ in range(400):p.advance(.02)
    p.input(False);release=p.position()
    for _ in range(30):p.advance(.02)
    stopped=p.position()
    assert p.rate==0 and max(abs(a-b) for a,b in zip(stopped,release))<=.0051
    for _ in range(100):p.advance(.02)
    assert p.position()==stopped
    p.input(True)
    for _ in range(100):p.advance(.02)
    assert p.position()!=stopped
    p.interrupt();p.input(True)
    assert not p.held
    p.input(False);p.input(True)
    for _ in range(math.ceil(p.total/.02)+100):p.advance(.02)
    assert p.position()==tuple(points[-1]) and p.rate==0
    p=PathReference(points);p.input(True);p.advance(.5)
    assert p.fault and p.position()==tuple(points[0])
    print(json.dumps(dict(robot_io=False,tests=['idle','release_stop','hold','resume','focus_loss',
                     'end_stop','clock_gap'],passed=True)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--preview',type=Path)
    args=ap.parse_args()
    if args.self_test:self_test()
    else:preview(args.preview)

"""Offline reconstruction of recorded failed unfold; no robot transport."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT/'outputs/vd22_sdk_ackhold_20261123'
OUT = ROOT/'outputs/vd22_stop_pose_review_20261123'
sys.path[:0] = [str(BUNDLE), str(BUNDLE/'python'), str(BUNDLE/'python/vision')]
from live_geometry import AboveBaseClearance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = [json.loads(s) for s in (OUT/'control.jsonl').read_text().splitlines()]
i = next(i for i,r in enumerate(rows) if r.get('first_acquired_failure'))
row = rows[i]
names = json.loads((BUNDLE/'profile.json').read_text())['joint_names']
guard = AboveBaseClearance(BUNDLE/'model/robot.urdf', names)
fig, axes = plt.subplots(1,2,figsize=(13,5))
result = {'time':row['time'], 'reason':row['reason'], 'robot_io':False,
          'fixture_collision_model_present':False, 'poses':{}}
for label, raw, color in [('measured',row['q'],'tab:blue'),
                         ('last_target',rows[i-1]['command'],'tab:orange')]:
    q = np.asarray(raw)
    poses = guard.poses(q)
    link, off, fixed, half = guard.tube
    p,R = poses[link];center=p+R@off;axis=(R@fixed)[:,2]
    points=center+np.linspace(-half[2],half[2],111)[:,None]*axis
    cover=np.hypot(half[0],2*half[2]/220)
    distances=[]
    for link,off,fixed,size in guard.parts:
        p,R=poses[link]
        local=(points-(p+R@off))@(R@fixed)
        d=float(np.linalg.norm(np.maximum(abs(local)-size,0),axis=1).min()-cover)
        distances.append({'link':link,'clearance_lower_bound_m':d})
    arm=np.array([poses[f'link{j:02d}'][0] for j in range(7)])
    result['poses'][label]={'arm_q_rad':[q[names.index(f'joint{j}')] for j in range(1,7)],
        'closest_model_parts':sorted(distances,key=lambda x:x['clearance_lower_bound_m'])[:5],
        'tube_endpoints_base_m':points[[0,-1]].tolist()}
    for ax,(a,b,title) in zip(axes,[(0,2,'Side view (base X-Z)'),(0,1,'Top view (base X-Y)')]):
        ax.plot(arm[:,a],arm[:,b],'-o',color=color,label=label+' arm joints')
        ax.plot(points[:,a],points[:,b],color=color,linewidth=7,alpha=.35,label=label+' tube axis')
        ax.set_title(title);ax.set_xlabel('base X (m)');ax.set_ylabel('base '+('Z' if b==2 else 'Y')+' (m)')
        ax.grid();ax.axis('equal')
axes[0].legend(fontsize=8)
fig.suptitle('Recorded failure: joint skeleton + tube axis; printed fixture NOT modeled')
fig.tight_layout();fig.savefig(OUT/'stop_pose.png',dpi=150)
(OUT/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

"""Compare matched closed-loop whole-hand trials, without changing acceptance."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/rigid_pebble_1130'
EV=ROOT/'docs/evidence/rigid_pebble'
summary={}
fig,axes=plt.subplots(4,2,figsize=(12,12),sharex=True,constrained_layout=True)
for col,side in enumerate(('left','right')):
 summary[side]={}
 for profile,color in [('elliptic10','tab:blue'),('elliptic100','tab:orange')]:
  tag=f'{side}_antipodal_10mm_grip0.75_com_solver_{profile}'
  r=json.loads((OUT/(tag+'_result.json')).read_text())
  a=np.genfromtxt(OUT/(tag+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')
  assert r['solver_profile']==profile and r['max_target_indent_mm']==4 and r['grip_target_each_finger_N']==.75
  summary[side][profile]={k:r[k] for k in ('passed','stop','seconds','wrist_freeze_time_s','max_stationary_hold_s','max_unsupported_hold_s','max_lift_mm','max_target_overlap_mm','max_self_contact_N')}
  for row,key in enumerate(('lift_mm','thumb_N','hand_up_N','stationary_held_s')):
   axes[row,col].plot(a['time_s'],a[key],color=color,label=profile)
  axes[1,col].plot(a['time_s'],a['index_N'],color=color,linestyle='--')
  axes[2,col].plot(a['time_s'],a['external_support_normal_N'],color=color,linestyle=':')
  if r['wrist_freeze_time_s'] is not None:
   for row in range(4):axes[row,col].axvline(r['wrist_freeze_time_s'],color=color,linestyle='--',alpha=.4)
 axes[0,col].set_title(side)
 axes[2,col].axhline(.4905,color='black',linestyle='--',alpha=.5)
 axes[3,col].set_xlabel('Physics time (s)')
 for row,label in enumerate(('Stone rise (mm)','Normal force (N)','Vertical / support force (N)','Stationary valid hold (s)')):
  axes[row,col].set_ylabel(label);axes[row,col].grid(alpha=.2);axes[row,col].legend(fontsize=8)
fig.suptitle('Whole-hand solver comparison: same geometry, targets and feedback controller\nDashed finger force = index; dotted force = external support; vertical lines = wrist stop')
fig.savefig(OUT/'com_solver_comparison.png',dpi=150)
(EV/'com_solver_comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

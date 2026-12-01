"""Compare recorded grip-target trials; never infer success from commanded force."""
from common import OUT,ROOT
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
summary={}
for col,side in enumerate(['left','right']):
 summary[side]={}
 for target,color in [(.5,'#777777'),(.75,'#0072B2'),(1.,'#D55E00')]:
  tag=f'{side}_antipodal_10mm'+(f'_grip{target:g}' if target!=.5 else '')
  report=json.loads((OUT/(tag+'_result.json')).read_text())
  rows=list(csv.DictReader((OUT/(tag+'.csv')).open()))
  a=lambda key:np.array([float(r[key]) for r in rows])
  t=a('time_s');gate=report['lift_gate_started_s'];pre=t<gate if gate is not None else np.ones(len(t),dtype=bool)
  report['max_min_finger_load_N']=float(np.minimum(a('thumb_N'),a('index_N')).max())
  report['max_prelift_min_finger_load_N']=float(np.minimum(a('thumb_N'),a('index_N'))[pre].max())
  report['final_thumb_N']=float(a('thumb_N')[-1]);report['final_index_N']=float(a('index_N')[-1])
  report['final_indent_mm']=[float(a(k)[-1]) for k in ['thumb_indent_mm','index_indent_mm']]
  summary[side][str(target)]=report
  axes[0,col].plot(t,a('thumb_N'),color=color,label=f'{target:g} N target: thumb')
  axes[0,col].plot(t,a('index_N'),'--',color=color,label=f'{target:g} N target: index')
  axes[1,col].plot(t,a('hand_up_N'),color=color,label=f'{target:g} N target')
  axes[2,col].plot(t,a('lift_mm'),color=color)
  if gate is not None:
   for ax in axes[:,col]:ax.axvline(gate,color=color,alpha=.35,ls=':')
 axes[0,col].set_title(side)
 axes[1,col].axhline(.4905,color='black',ls='--',label='stone weight')
 axes[2,col].axhline(2,color='black',ls=':',label='2 mm lift criterion')
 for row,label in enumerate(['Finger normal force (N)','Hand upward force (N)','Actual stone rise (mm)']):
  axes[row,col].set_ylabel(label);axes[row,col].grid(alpha=.25)
 axes[0,col].legend(fontsize=8);axes[1,col].legend(fontsize=8);axes[2,col].set_xlabel('Physics time (s)')
fig.suptitle('Grip target sweep: same hand, friction 0.9 and torque caps; dotted lines = lift gate')
fig.tight_layout();fig.savefig(OUT/'grip_target_sweep.png',dpi=140)
(ROOT/'docs/evidence/rigid_pebble/grip_target_sweep.json').write_text(json.dumps(summary,indent=2)+'\n')
for side,trials in summary.items():
 for target,r in trials.items():
  print(side,target,{k:r[k] for k in ['stop','lift_gate_started_s','max_prelift_min_finger_load_N','max_lift_mm','max_unsupported_hold_s','max_target_overlap_mm','final_thumb_N','final_index_N','final_indent_mm']})

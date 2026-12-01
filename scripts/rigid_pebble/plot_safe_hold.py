from pathlib import Path
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2];out=root/'outputs/rigid_pebble_1130'
fig,axes=plt.subplots(4,2,figsize=(12,11),sharex=True,constrained_layout=True)
for col,side in enumerate(['left','right']):
 for profile,color in [('elliptic10','tab:blue'),('elliptic100','tab:orange')]:
  tag=f'{side}_antipodal_10mm_grip0.75_com_safe_{profile}'
  a=np.genfromtxt(out/(tag+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')
  for row,key in enumerate(['bottom_clearance_mm','max_target_overlap_mm','commanded_lift_mm','hand_up_N']):
   axes[row,col].plot(a['time_s'],a[key],label=profile,color=color)
  axes[3,col].plot(a['time_s'],a['external_support_normal_N'],linestyle=':',color=color)
 axes[0,col].set_title(side);axes[0,col].axhline(3,color='black',linestyle='--');axes[0,col].axhline(0,color='gray',linestyle=':')
 axes[1,col].axhline(.8,color='red',linestyle='--');axes[1,col].axhline(.74,color='gray',linestyle=':')
 axes[3,col].axhline(.4905,color='black',linestyle='--');axes[3,col].set_xlabel('Physics time (s)')
 for row,label in enumerate(['Bottom clearance (mm)','Contact penetration (mm)','Commanded wrist lift (mm)','Upward / support force (N)']):
  axes[row,col].set_ylabel(label);axes[row,col].legend(fontsize=8);axes[row,col].grid(alpha=.2)
fig.suptitle('Clearance and all-phase depth guard validation\nFreeze threshold: 3 mm actual bottom clearance; dotted force: external support')
fig.savefig(out/'com_safe_curves.png',dpi=140)

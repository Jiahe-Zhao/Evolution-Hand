"""Summarize force-gated trials and check that no early lift was commanded."""
from common import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
summary={};fig,axs=plt.subplots(3,1,figsize=(9,9),sharex=True)
for side in ['left','right']:
 tag=side+'_force_tracking_2.5mm';meta=json.loads((OUT/(tag+'_result.json')).read_text());z=np.load(OUT/(tag+'.npz'))
 rows=list(csv.DictReader((OUT/(tag+'.csv')).open()));get=lambda key:np.array([float(r[key]) for r in rows]);t=get('time_s')
 first=np.flatnonzero(get('commanded_lift_mm')>0)
 if meta['lift_gate_started_s'] is None:assert len(first)==0,'Lift happened before grip gate'
 else:assert get('grip_ready_s')[first[0]]>=.2
 bi=next(i for i,n in enumerate(z['body_names']) if str(n).endswith('/item'))
 xy=np.linalg.norm(z['body_q'][:,bi,:2]-z['body_q'][0,bi,:2],axis=1)*1000
 summary[side]={'stop':meta['stop'],'seconds':meta['seconds'],'lift_started_s':meta['lift_gate_started_s'],'max_thumb_N':float(max(get('thumb_N'))),'max_index_N':float(max(get('index_N'))),'max_hand_up_N':float(max(get('hand_up_N'))),'max_commanded_lift_mm':float(max(get('commanded_lift_mm'))),'stone_max_xy_motion_mm':float(max(xy)),'unsupported_hold_s':meta['max_unsupported_hold_s'],'sampled_max_self_contact_N':meta['max_self_contact_N'],'max_target_overlap_mm':meta['max_target_overlap_mm'],'all_finite':bool(np.isfinite(z['joint_q']).all() and np.isfinite(z['body_q']).all()),'gate_check_passed':True}
 axs[0].plot(t,get('thumb_N'),label=side+' thumb');axs[0].plot(t,get('index_N'),'--',label=side+' index')
 axs[1].plot(t,get('commanded_lift_mm'),label=side+' commanded lift')
 axs[2].plot(t,xy,label=side+' stone lateral movement')
axs[0].axhline(.35,color='black',ls=':',label='each-finger lift gate');axs[0].set_ylabel('Normal force (N)');axs[1].set_ylabel('Commanded lift (mm)');axs[2].set_ylabel('Lateral motion (mm)');axs[2].set_xlabel('Physics time (s)')
for ax in axs:ax.legend();ax.grid(alpha=.25)
fig.suptitle('Tighten first; lift only after measured grip gate');fig.tight_layout();fig.savefig(OUT/'force_gated_summary.png',dpi=110)
(OUT/'force_gated_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


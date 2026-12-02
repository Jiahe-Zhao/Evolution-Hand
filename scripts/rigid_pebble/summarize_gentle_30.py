"""Archive the next-stage 30-second hold without relaxing acceptance."""
from pathlib import Path
import csv,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/rigid_pebble_1130';EV=ROOT/'docs/evidence/rigid_pebble/gentle_30_20261202';EV.mkdir(parents=True,exist_ok=True)
summary={};fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
for col,(side,label) in enumerate([('left','gentle_xp_30s'),('right','gentle_nominal_30s')]):
 tag=f'{side}_antipodal_10mm_grip0.75_{label}';r=json.loads((OUT/(tag+'_result.json')).read_text());a=list(csv.DictReader((OUT/(tag+'.csv')).open()));z=np.load(OUT/(tag+'.npz'));freeze=r['wrist_freeze_time_s'];assert freeze is not None
 v=lambda key:np.array([float(x[key]) for x in a]);t=v('time_s')-freeze;mask=t>0;held=v('stationary_held_s');loss=np.flatnonzero(mask&(held==0));contact=np.flatnonzero(mask&(v('external_support_normal_N')>=.02))
 report={k:r[k] for k in ['passed','stop','requested_hold_seconds','max_stationary_hold_s','max_target_overlap_mm','max_self_contact_N','seconds','wrist_freeze_time_s','freeze_actual_clearance_mm']}
 report.update(first_hold_loss_after_stop_s=None if not len(loss) else float(t[loss[0]]),first_external_support_after_stop_s=None if not len(contact) else float(t[contact[0]]),min_hold_window_clearance_mm=float(v('bottom_clearance_mm')[mask].min()),final_clearance_mm=float(v('bottom_clearance_mm')[-1]),final_support_N=float(v('external_support_normal_N')[-1]),wrist_target_peak_to_peak=np.ptp(z['target'][mask,:6],axis=0).tolist(),finite=bool(np.isfinite(z['body_q']).all() and np.isfinite(z['joint_q']).all()))
 summary[side]=report
 for ext in ['.csv','_result.json']:shutil.copy2(OUT/(tag+ext),EV/(tag+ext))
 axes[0,col].plot(t,v('bottom_clearance_mm'));axes[0,col].axhline(0,color='black',ls=':');axes[0,col].set_title(side)
 axes[1,col].plot(t,v('hand_up_N'),label='hand upward');axes[1,col].plot(t,v('external_support_normal_N'),ls=':',label='external support');axes[1,col].axhline(.4905,color='gray',ls='--');axes[1,col].legend()
 axes[2,col].plot(t,held);axes[2,col].axhline(30,color='gray',ls='--')
 for row,text in enumerate(['Bottom clearance (mm)','Force (N)','Continuous valid hold (s)']):
  axes[row,col].set_ylabel(text);axes[row,col].set_xlabel('Seconds after wrist stop');axes[row,col].set_xlim(left=0);axes[row,col].grid(alpha=.25)
fig.suptitle('Next-stage 30-second hold: unchanged gentle control and 0.8 mm penetration limit')
fig.savefig(OUT/'gentle_30_curves.png',dpi=140);shutil.copy2(OUT/'gentle_30_curves.png',EV/'curves.png')
(EV/'audit.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

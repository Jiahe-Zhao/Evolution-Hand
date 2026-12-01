from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation as R
root=Path(__file__).resolve().parents[2];out=root/'outputs/rigid_pebble_1130';report={}
for side in ['left','right']:
 for profile in ['elliptic10','elliptic100']:
  tag=f'{side}_antipodal_10mm_grip0.75_com_solver_{profile}'
  a=np.genfromtxt(out/(tag+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8');z=np.load(out/(tag+'.npz'));meta=json.loads((out/(tag+'_result.json')).read_text());names=list(map(str,z['body_names']));item=next(i for i,n in enumerate(names) if n.rsplit('/',1)[-1]=='item');b=z['body_q'];t=a['time_s'];freeze=meta['wrist_freeze_time_s'];ref=np.searchsorted(t,freeze if freeze else meta['lift_gate_started_s']);rot=R.from_quat(b[:,item,3:]);angle=np.rad2deg((rot[ref].inv()*rot).magnitude());events=json.loads((out/(tag+'_contacts.json')).read_text())
  snapshots=[]
  times=[meta['lift_gate_started_s'],freeze, None if freeze is None else freeze+.1,None if freeze is None else freeze+.5,None if freeze is None else freeze+1,t[-1]]
  for tt in times:
   if tt is None:continue
   k=min(np.searchsorted(t,tt),len(t)-1);r={key:float(a[key][k]) for key in ['time_s','thumb_N','index_N','hand_up_N','external_support_normal_N','lift_mm','max_target_overlap_mm','slip_extra_mm','thumb_indent_mm','index_indent_mm','hand_torque_about_com_Nm']};r['rotation_from_reference_deg']=float(angle[k]);r['stone_drop_from_reference_mm']=float((b[ref,item,2]-b[k,item,2])*1000)
   r['contact_force_snapshot']=[]
   for group in [0,1]:
    e=np.array([v for v in events[k] if v[6]==group]);
    if len(e):
     force=e[:,3:6].sum(0);r['contact_force_snapshot'].append(dict(group=group,force_N=force.tolist(),point_m=e[:,:3].mean(0).tolist(),normal_world=e[:,7:10].mean(0).tolist()))
   snapshots.append(r)
  after=np.arange(len(t))>=ref
  def first(mask):
   ids=np.flatnonzero(after&mask);return None if not len(ids) else float(t[ids[0]])
  report[side+'_'+profile]=dict(reference_s=float(t[ref]),reference_type='wrist_stop' if freeze else 'lift_start',first_up_below_90pct_weight_s=first(a['hand_up_N']<.9*.4905),first_external_support_above_002N_s=first(a['external_support_normal_N']>=.02),first_depth_above_074mm_s=first(a['max_target_overlap_mm']>=.74),max_rotation_after_reference_deg=float(angle[ref:].max()),snapshots=snapshots)
(root/'docs/evidence/rigid_pebble/hold_failure_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('Saved docs/evidence/rigid_pebble/hold_failure_audit.json')

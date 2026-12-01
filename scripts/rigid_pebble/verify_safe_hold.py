"""Audit new guard behavior against saved executed traces, not intended targets."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/rigid_pebble_1130';EV=ROOT/'docs/evidence/rigid_pebble'
result={}
for profile in ['elliptic10','elliptic100']:
 for side in ['left','right']:
  tag=f'{side}_antipodal_10mm_grip0.75_com_safe_{profile}'
  r=json.loads((OUT/(tag+'_result.json')).read_text());rows=list(csv.DictReader((OUT/(tag+'.csv')).open()));z=np.load(OUT/(tag+'.npz'))
  freeze=r['wrist_freeze_time_s'];lift_violations=[];closure_violations=[]
  for previous,current in zip(rows,rows[1:]):
   if current['depth_guard_active']=='True':
    if float(current['commanded_lift_mm'])>float(previous['commanded_lift_mm'])+1e-7:lift_violations.append(float(current['time_s']))
    if any(float(current[k])>float(previous[k])+1e-7 for k in ['thumb_indent_mm','index_indent_mm']):closure_violations.append(float(current['time_s']))
  freeze_valid=None
  if freeze is not None:
   i=int(np.argmin(abs(z['time']-freeze)))
   freeze_valid=all(float(v['bottom_clearance_mm'])>=3 and float(v['external_support_normal_N'])<.02 and min(float(v['thumb_N']),float(v['index_N']))>.02 for v in rows[max(0,i-9):i+1])
  entry={k:r[k] for k in ['stop','passed','seconds','freeze_actual_clearance_mm','max_bottom_clearance_mm','max_stationary_hold_s','max_unsupported_hold_s','max_target_overlap_mm','depth_guard_samples']}
  entry.update(freeze_window_valid=freeze_valid,lift_during_guard=lift_violations,closure_during_guard=closure_violations,finite_states=bool(np.isfinite(z['body_q']).all() and np.isfinite(z['joint_q']).all()),first_guard_time_s=next((float(v['time_s']) for v in rows if v['depth_guard_active']=='True'),None))
  if freeze is not None:
   selected=[v for v in rows if float(v['time_s'])>freeze];mask=z['time']>freeze
   entry.update(min_hold_bottom_clearance_mm=min(float(v['bottom_clearance_mm']) for v in selected),max_hold_external_support_N=max(float(v['external_support_normal_N']) for v in selected),wrist_target_peak_to_peak=np.ptp(z['target'][mask,:6],axis=0).tolist(),end_upward_force_N=float(rows[-1]['hand_up_N']))
  result[side+'_'+profile]=entry
(EV/'com_safe_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

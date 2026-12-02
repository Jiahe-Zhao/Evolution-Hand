"""Recheck all four saved rigid latch trials; no simulator or controller calls."""
from pathlib import Path
import json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/rigid_latch16';reports=[]
for side in ['left','right']:
 for mode in ['hand','direct']:
  tag=f'{side}_{mode}_v3';m=json.loads((OUT/(tag+'_result.json')).read_text());z=np.load(OUT/(tag+'.npz'));rows=list(csv.DictReader((OUT/(tag+'.csv')).open()));v=lambda key:np.array([float(r[key]) for r in rows]);t=v('time_s');hold=t>=m['hold_started_s']
  checks=dict(finite=bool(np.isfinite(z['body_q']).all() and np.isfinite(z['joint_q']).all()),completed=m['stop']=='completed',penetration=bool(max(v('max_depth_mm'))<=.8),self_contact=bool(max(v('self_peak_N'))<=1),hold_duration=m['hold_duration_s']>=.6,tactile_response=bool(max(v('tactile_sum_N'))>.01))
  if mode=='hand':
   unlock=np.flatnonzero(v('bolt_mm')>8);checks.update(unlocked=bool(len(unlock)),locked_before_unlock=bool(len(unlock) and max(v('lid_deg')[:unlock[0]])<3),held_open=bool(np.all(v('lid_deg')[hold]>60)),actual_index_push=bool(max(v('index_bolt_N'))>.01),actual_index_pull=bool(max(v('index_lid_N'))>.01),bolt_within_travel=bool(max(v('bolt_mm'))<=18))
  else:checks.update(bolt_unchanged=bool(max(abs(v('bolt_mm')))<1),lid_stays_locked=bool(max(v('lid_deg'))<3),actual_pull=bool(max(v('index_lid_N'))>.01),lock_resisted=bool(max(v('ear_tongue_N'))>.01))
  contact=json.loads((OUT/(tag+'_contacts.json')).read_text());pad={}
  for frame in contact:
   for event in frame:
    if event['hand']=='mechanism':continue
    key=event['hand']+'|'+event['other'];pad[key]=max(pad.get(key,0),event['normal_N'])
  report=dict(tag=tag,passed=all(checks.values()),checks=checks,seconds=float(t[-1]),bolt_max_mm=float(max(v('bolt_mm'))),lid_max_deg=float(max(v('lid_deg'))),lid_final_deg=float(v('lid_deg')[-1]),hold_min_lid_deg=float(min(v('lid_deg')[hold])),hold_duration_s=m['hold_duration_s'],max_depth_mm=float(max(v('max_depth_mm'))),self_peak_N=float(max(v('self_peak_N'))),index_bolt_peak_N=float(max(v('index_bolt_N'))),index_lid_peak_N=float(max(v('index_lid_N'))),lock_peak_N=float(max(v('ear_tongue_N'))),contact_body_peak_N=pad)
  reports.append(report)
result=dict(passed=all(r['passed'] for r in reports),cases=reports,sampling_hz=100,scope='two fixed initial states, one positive and negative per hand; no randomization or training')
(OUT/'acceptance_v3.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert result['passed']

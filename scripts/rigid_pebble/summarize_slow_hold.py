"""Summarize measured unsupported intervals without substituting commanded lift."""
from common import ROOT,OUT
import json,csv,shutil,argparse
ap=argparse.ArgumentParser();ap.add_argument("--run-label",default="slow_hold");args=ap.parse_args()
summary={}
ev=ROOT/'docs/evidence/rigid_pebble'
for side in ['left','right']:
 tag=f'{side}_antipodal_10mm_grip0.75_{args.run_label}'
 r=json.loads((OUT/(tag+'_result.json')).read_text());rows=list(csv.DictReader((OUT/(tag+'.csv')).open()))
 best=current=0.
 for row in rows:
  free=float(row['external_support_normal_N'])<.02 and min(float(row['thumb_N']),float(row['index_N']))>.02
  current=current+.01 if free else 0.;best=max(best,current)
 r['longest_low_support_with_two_contacts_s']=best
 r['min_external_support_normal_N']=min(float(x['external_support_normal_N']) for x in rows)
 r['max_commanded_lift_mm']=max(float(x['commanded_lift_mm']) for x in rows)
 r['final_hand_up_N']=float(rows[-1]['hand_up_N']);r['final_support_up_N']=float(rows[-1]['support_up_N'])
 gate=r['lift_gate_started_s'];r['no_lift_before_gate']=all(float(x['commanded_lift_mm'])==0 for x in rows if gate is None or float(x['time_s'])<=gate)
 summary[side]=r
 for suffix in ['.csv','_result.json']:shutil.copy2(OUT/(tag+suffix),ev/(tag+suffix))
 print(side,json.dumps({k:v for k,v in r.items() if k!='plan'}))
(ev/(args.run_label+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')

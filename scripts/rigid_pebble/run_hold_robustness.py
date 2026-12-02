"""Fixed, predeclared bilateral perturbations; long hold only if all ten pass."""
from pathlib import Path
import sys,subprocess,json,csv,shutil,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--label-prefix',default='robust');ap.add_argument('--evidence-name',default='robustness_20261201');args=ap.parse_args()
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/rigid_pebble_1130';EV=ROOT/'docs/evidence/rigid_pebble'/args.evidence_name;EV.mkdir(parents=True,exist_ok=True)
CASES=[('nominal',0,0,0),('xp',.5,0,3),('xm',-.5,0,-3),('yp',0,.5,-3),('ym',0,-.5,3)]
manifest={'cases':CASES,'controller':'clearance_depth_v1','solver':'elliptic100','concurrent_runs':2,'gate':'all 10 short trials must pass before bilateral 30-second trials','results':[]}
(EV/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def run(side,case,seconds=10):
 name,dx,dy,yaw=case;label=f'{args.label_prefix}_{name}_{seconds}s';tag=f'{side}_antipodal_10mm_grip0.75_{label}'
 command=[sys.executable,str(ROOT/'scripts/rigid_pebble/run_antipodal.py'),'--side',side,'--plan-name','com0','--solver-profile','elliptic100','--grip-target','.75','--lift-seconds','3','--post-gate-seconds',str(seconds+12),'--maintain-force','.525','--max-indent-mm','4','--stationary-hold','--hold-seconds',str(seconds),'--stone-dx-mm',str(dx),'--stone-dy-mm',str(dy),'--stone-yaw-deg',str(yaw),'--run-label',label]
 with (OUT/(tag+'.log')).open('w') as f:proc=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 result={'side':side,'case':name,'hold_seconds':seconds,'command':command,'exit_code':proc.returncode}
 if proc.returncode==0:
  r=json.loads((OUT/(tag+'_result.json')).read_text());rows=list(csv.DictReader((OUT/(tag+'.csv')).open()));z=np.load(OUT/(tag+'.npz'));freeze=r['wrist_freeze_time_s'];sel=[v for v in rows if freeze is not None and float(v['time_s'])>freeze]
  result.update({k:r[k] for k in ['passed','stop','max_stationary_hold_s','max_bottom_clearance_mm','freeze_actual_clearance_mm','max_target_overlap_mm','initial_object_pose_xyzw']})
  result['finite_states']=bool(np.isfinite(z['body_q']).all() and np.isfinite(z['joint_q']).all())
  if sel:
   result['min_hold_clearance_mm']=min(float(v['bottom_clearance_mm']) for v in sel);result['max_hold_support_N']=max(float(v['external_support_normal_N']) for v in sel);result['wrist_target_peak_to_peak']=np.ptp(z['target'][z['time']>freeze,:6],axis=0).tolist()
  for suffix in ['.csv','_result.json']:shutil.copy2(OUT/(tag+suffix),EV/(tag+suffix))
 else:result['passed']=False
 print(json.dumps(result),flush=True)
 return result
with ThreadPoolExecutor(max_workers=2) as pool:
 for case in CASES:
  futures=[pool.submit(run,side,case) for side in ['left','right']]
  manifest['results'].extend(f.result() for f in futures)
  (EV/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 if all(r['passed'] for r in manifest['results']):
  futures=[pool.submit(run,side,CASES[0],30) for side in ['left','right']]
  manifest['long_results']=[f.result() for f in futures]
 else:manifest['long_stage']='not_started_short_gate_failed'
(EV/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('COMPLETE',flush=True)

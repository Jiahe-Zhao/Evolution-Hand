"""Two COM-relative grasp-line heights; hand geometry and acceptance gates unchanged."""
from antipodal_plan import *
import argparse,subprocess
ap=argparse.ArgumentParser();ap.add_argument('--side',required=True);a=ap.parse_args()
for label,offset in [('com0',0.),('com_low075',-.75)]:
 h,_,_=build(a.side);source=np.load(ASSETS/'recorded_rigid_motion.npz');q=remap_q(h,source['initial_q']);old=json.loads((ASSETS/f'antipodal_front_edge_{a.side}.json').read_text());q[h.action_indices]=np.array(old['q'])*h.signs;initialize(h,q)
 planner=PinchPlanner(h,q,height_offset_mm=offset,horizontal_press=True,center_mode='com');r=planner.plan();(ASSETS/f'antipodal_{label}_{a.side}.json').write_text(json.dumps(r,indent=2)+'\n');print('COM_PLAN',a.side,label,r['feasible'],r['chosen'],flush=True)
 if not r['feasible']:continue
 with (OUT/f'{a.side}_{label}_run.log').open('w') as log:
  subprocess.run([sys.executable,str(ROOT/'scripts/rigid_pebble/run_antipodal.py'),'--side',a.side,'--plan-name',label,'--solver-profile','elliptic10','--grip-target','.75','--lift-seconds','3','--post-gate-seconds','8','--maintain-force','.525','--max-indent-mm','4','--run-label',label],stdout=log,stderr=subprocess.STDOUT,check=True)
 print('COM_RUN_FINISHED',a.side,label,flush=True)

from antipodal_plan import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--side',required=True);ap.add_argument('--lower-mm',type=float,default=2.);a=ap.parse_args()
h,_,_=build(a.side);source=np.load(ASSETS/'recorded_rigid_motion.npz');q=remap_q(h,source['initial_q']);old=json.loads((ASSETS/f'antipodal_front_edge_{a.side}.json').read_text());q[h.action_indices]=np.array(old['q'])*h.signs;initialize(h,q)
p=PinchPlanner(h,q,height_offset_mm=-a.lower_mm,horizontal_press=True);r=p.plan();out=ASSETS/f'antipodal_lower{a.lower_mm:g}_{a.side}.json';out.write_text(json.dumps(r,indent=2));print('LOWER_PLAN',out,r['feasible'],r['chosen'],flush=True)

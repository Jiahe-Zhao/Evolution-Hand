"""Check physical exclusion parity and catch the archived colliding target."""
from antipodal_plan import *
results={}
for side in ['left','right']:
 h,_,_=build(side);q=remap_q(h,np.load(ASSETS/'recorded_rigid_motion.npz')['initial_q']);p=PinchPlanner(h,q)
 names={frozenset(pair) for pair in p.self_clear_names}
 assert frozenset(['link_3_0','link_1_0']) in names
 assert all(frozenset(pair) not in names for pair in h.internal_palm_pairs)
 plan=json.loads((ASSETS/f'antipodal_com0_{side}.json').read_text());p.forward(np.array(plan['q']));gap=float(p.gaps().min())
 assert gap>.0001
 results[side]=dict(self_pairs=len(names),initial_min_gap_mm=gap*1000,physics_filters_preserved=True)
 if side=='left':
  fixture=json.loads((ASSETS/'colliding_target_left_xp.json').read_text());p.forward(np.array(fixture['target_canonical']));i=next(i for i,pair in enumerate(p.self_clear_names) if set(pair)=={'link_3_0','link_1_0'});d=float(p.gaps()[i]);assert d<.0003
  results[side]['archived_bad_target_pair_gap_mm']=d*1000
EV=ROOT/'docs/evidence/rigid_pebble/planner_pairs_20261202';EV.mkdir(parents=True,exist_ok=True);(EV/'pair_coverage.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))

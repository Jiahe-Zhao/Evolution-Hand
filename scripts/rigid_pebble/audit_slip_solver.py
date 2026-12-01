"""Diagnostic fixed-target replay; no contact-overlap stop, NOT an acceptance run."""
from common import *
import argparse,csv
ap=argparse.ArgumentParser();ap.add_argument('--side',default='left');ap.add_argument('--profile',choices=['base','elliptic','elliptic10'],default='base');a=ap.parse_args()
h,_,_=build(a.side)
if a.profile!='base':
 h.rigid=newton.solvers.SolverMuJoCo(h.model,use_mujoco_cpu=False,use_mujoco_contacts=True,iterations=40,nconmax=4096,njmax=8192,integrator='implicitfast',cone='elliptic',impratio=10. if a.profile=='elliptic10' else 1.)
 h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
z=np.load(OUT/f'{a.side}_antipodal_10mm_grip0.75_slow_hold.npz');plan=json.loads((ASSETS/f'antipodal_front_edge_{a.side}.json').read_text());source=np.load(ASSETS/'recorded_rigid_motion.npz');q=remap_q(h,source['initial_q']);q[h.action_indices]=np.array(plan['q'])*h.signs;initialize(h,q)
caps=h.caps.numpy()
# Match the original controller's exact name groups.
from antipodal_plan import PinchPlanner
p=PinchPlanner(h,q)
for k,n in enumerate(h.action_names):
 if n in p.finger_names[:5]:caps[h.action_indices[k]]=.2
 if n in p.finger_names[5:]:caps[h.action_indices[k]]=.1
h.caps.assign(caps);instrument(h);start=h.state.body_q.numpy()[h.item].copy();rows=[];held=best=0.;peak_overlap=0.
for i,target in enumerate(z['target']):
 h.set_targets(target);h.stone_impulse.zero_();h.stone_normal_impulse.zero_();h.advance(.01)
 ct=h.contact_records();dist=h.rigid.mjw_data.contact.dist.numpy().ravel();nct=len(ct['shape0']);peak_overlap=max(peak_overlap,float(max(0.,-dist[:nct].min())*1000) if nct else 0.)
 b=h.state.body_q.numpy();f=h.stone_impulse.numpy()/.01;n=h.stone_normal_impulse.numpy()/.01;rise=float((b[h.item,2]-start[2])*1000)
 held=held+.01 if rise>=2 and n[3]<.02 and min(n[:2])>.02 else 0.;best=max(best,held)
 rows.append(dict(time=h.time,rise_mm=rise,thumb_N=float(n[0]),index_N=float(n[1]),up_N=float(f[:3,2].sum()),support_N=float(n[3]),finite=bool(np.isfinite(b).all())))
 if not rows[-1]['finite']:break
result=dict(max_all_contact_overlap_mm=peak_overlap,side=a.side,profile=a.profile,cone=int(h.rigid.mj_model.opt.cone),impratio=float(h.rigid.mj_model.opt.impratio),max_rise_mm=max(r['rise_mm'] for r in rows),min_support_N=min(r['support_N'] for r in rows),hold_s=best,final=rows[-1],frames=len(rows))
(OUT/f'solver_audit_{a.side}_{a.profile}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
with (OUT/f'solver_audit_{a.side}_{a.profile}.csv').open('w') as out:w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)

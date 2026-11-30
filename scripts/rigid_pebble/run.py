"""Measured rigid pebble replay and a bounded contact-distance retarget trial."""
from common import *
from scipy.optimize import least_squares
import argparse,csv,time
p=argparse.ArgumentParser();p.add_argument('--side',choices=['left','right'],default='left');p.add_argument('--mode',choices=['replay','retarget','constrained'],default='replay');p.add_argument('--lift-mm',type=float,default=2.5);a=p.parse_args()
tag=f'{a.side}_{a.mode}_{a.lift_mm:g}mm'
h,c,xml=build(a.side);source=np.load(ASSETS/'recorded_rigid_motion.npz')
q0=remap_q(h,source['initial_q']);initialize(h,q0)
expected=source['initial_body_q'][:h.hand_body_count,:3]
if a.side=='right':expected=expected@S+SHIFT
fk_error=float(np.max(np.linalg.norm(h.state.body_q.numpy()[:h.hand_body_count,:3]-expected,axis=1)))
m,d=native_fk(h,q0)
mapping=h.rigid.mjc_geom_to_newton_shape.numpy()[0];sb=h.model.shape_body.numpy()
groups=[['thumb_sweep','arch_1','thumb_axial','digit_1_flex_1','digit_1_flex_2'],['arch_2','digit_2_flex_1','digit_2_flex_2','digit_2_flex_3']]
ids=[np.array([h.action_names.index(n) for n in group]) for group in groups]
caps=h.caps.numpy()
for idx,limit in zip(ids,[.2,.1]):caps[h.action_indices[idx]]=limit
h.caps.assign(caps)
stone_shape=next(i for i,n in enumerate(h.model.shape_label) if str(n).rsplit('/',1)[-1]=='stone0')
stone_geom=int(np.flatnonzero(mapping==stone_shape)[0])
finger_geoms=[]
for name in ['link_1_2','link_2_3']:
 shape=next(row['shape'] for row in h.skin_manifest if row['body']==name)
 finger_geoms.append(int(np.flatnonzero(mapping==shape)[0]))
mids=[next(j for j in range(m.njnt) if m.joint(j).name.endswith('_Joints_'+name)) for name in h.action_names]
addresses=m.jnt_qposadr[mids]
def geometry(canonical):
 d.qpos[addresses]=canonical*h.signs
 mujoco.mj_forward(m,d)
 pairs=[];dist=[]
 for g in finger_geoms:
  points=np.zeros(6);dist.append(mujoco.mj_geomDistance(m,d,g,stone_geom,.2,points));pairs.append(points)
 return np.array(dist),np.array(pairs)
seed=q0[h.action_indices]*h.signs;start_dist,start_pairs=geometry(seed)
# Constraints omitted by the original two-distance-only search.
skin_geoms={row['body']:int(np.flatnonzero(mapping==row['shape'])[0]) for row in h.skin_manifest}
tray_shape=next(i for i,n in enumerate(h.model.shape_label) if str(n).rsplit('/',1)[-1]=='tray')
tray_geom=int(np.flatnonzero(mapping==tray_shape)[0])
blocking_pair=(skin_geoms['link_2_0'],skin_geoms['link_1_1'])
clearance_pairs=[blocking_pair]+[(g,tray_geom) for g in skin_geoms.values()]
def clearances():
 return np.array([mujoco.mj_geomDistance(m,d,x,y,.05,np.zeros(6)) for x,y in clearance_pairs])
fit={}
open_q=seed.copy();close_q=seed.copy()
if a.mode in ['retarget','constrained']:
 selected=np.concatenate(ids);lower=np.maximum(h.action_lower[selected],seed[selected]-.35);upper=np.minimum(h.action_upper[selected],seed[selected]+.35)
 def solve(goal):
  def residual(x):
   q=seed.copy();q[selected]=x;dist,pts=geometry(q)
   return np.r_[dist-goal,.00015*(x-seed[selected]), 4*np.minimum(clearances()-.0005,0)] if a.mode=='constrained' else np.r_[dist-goal,.00015*(x-seed[selected])]
  res=least_squares(residual,np.clip(seed[selected],lower+1e-7,upper-1e-7),bounds=(lower,upper),diff_step=1e-4,max_nfev=300,gtol=1e-10,ftol=1e-10,xtol=1e-10)
  q=seed.copy();q[selected]=res.x
  dist=geometry(q)[0];clear=clearances()
  feasible=bool(np.max(abs(dist-goal))<.00005 and np.min(clear)>.00045)
  return q,dict(distance_mm=(dist*1000).tolist(),success=bool(res.success),geometric_feasible=feasible,optimizer_status=int(res.status),max_joint_change_rad=float(max(abs(res.x-seed[selected]))),min_clearance_mm=float(min(clear)*1000))
 open_q,fit['open']=solve(.0008);close_q,fit['close']=solve(-.00015)
 print('FIT',json.dumps(fit),flush=True)
 if a.mode=='constrained' and not all(x['geometric_feasible'] for x in fit.values()):raise RuntimeError('Constrained pose search did not reach contact and clearance tolerances')
 qinit=q0.copy();qinit[h.action_indices]=open_q*h.signs;initialize(h,qinit)
else:qinit=q0
instrument(h)
initial=h.state.body_q.numpy().copy();initial_stone=initial[h.item,:3].copy();mass=float(h.model.body_mass.numpy()[h.item]);assert abs(mass-.05)<1e-6
period=.01;duration=2.5 if a.mode=='replay' else 4.2
rows=[];body_frames=[];q_frames=[];target_frames=[];contact_frames=[]
hold=0.;best_hold=0.;stop='completed';wall=time.perf_counter()
local_up=R.from_quat(h.orientation).inv().apply([0,0,1.])
# Wrist canonical translation axes are mirrored in asset space.
if a.side=='right':local_up=A@local_up
for frame in range(round(duration/period)):
 t=frame*period
 if a.mode=='replay':
  canonical=np.array([np.interp(t,source['time'],source['joint_q'][:,i]) for i in h.action_indices])
  phase='replay_lift' if t>.1 else 'replay_preload'
 else:
  alpha=np.clip((t-.25)/.6,0,1);alpha=alpha*alpha*(3-2*alpha)
  canonical=open_q*(1-alpha)+close_q*alpha
  phase='settle' if t<.25 else 'close' if t<.85 else 'prelift' if t<1.2 else 'lift' if t<2.0 else 'hold'
  lift=np.clip((t-1.2)/.8,0,1);lift=lift*lift*(3-2*lift)*a.lift_mm/1000
  canonical[:3]+=local_up*lift
 canonical=np.clip(canonical,h.action_lower,h.action_upper)
 h.set_targets(canonical);h.stone_impulse.zero_();h.stone_normal_impulse.zero_();h.advance(period)
 bq=h.state.body_q.numpy();q=h.state.joint_q.numpy()
 if not np.isfinite(bq).all() or not np.isfinite(q).all():stop='nonfinite';break
 f=h.stone_impulse.numpy()/period;normal=h.stone_normal_impulse.numpy()/period
 rise=float((bq[h.item,2]-initial_stone[2])*1000)
 support=float(f[3,2]);up=float(f[:3,2].sum())
 qualified=rise>=2 and normal[3]<.02 and normal[0]>.02 and normal[1]>.02
 hold=hold+period if qualified else 0.;best_hold=max(best_hold,hold)
 rec=h.contact_records();other=[];depth=0.;self_peak=0.;self_pair=[];distances=h.rigid.mjw_data.contact.dist.numpy()
 for j,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
  x,y=sb[s0],sb[s1]
  force_mag=float(np.linalg.norm(rec['force_on_shape0_world_N'][j]))
  if 0<=x<h.hand_body_count and 0<=y<h.hand_body_count and force_mag>self_peak:
   self_peak=force_mag;self_pair=[h.body_names[x],h.body_names[y]]
  if h.item not in [x,y] or np.linalg.norm(rec['force_on_shape0_world_N'][j])<.001:continue
  depth=max(depth,max(0.,-float(distances[j]))*1000)
  force=rec['force_on_shape0_world_N'][j]*(1 if x==h.item else -1)
  body=y if x==h.item else x
  group=0 if body==h.thumb else 1 if body==h.index else 2 if 0<=body<h.hand_body_count else 3
  other.append(np.r_[rec['point_on_shape0_world_m'][j],force,group].tolist())
 row=dict(self_contact_peak_N=self_peak,self_contact_pair='|'.join(self_pair),max_finger_tracking_error_deg=float(np.max(np.abs(q[h.action_indices[6:]]*h.signs[6:]-canonical[6:]))*180/np.pi),max_target_overlap_mm=depth,external_support_normal_N=float(normal[3]),time_s=h.time,phase=phase,lift_mm=rise,thumb_N=float(normal[0]),index_N=float(normal[1]),other_hand_N=float(normal[2]),support_up_N=support,hand_up_N=up,weight_N=mass*9.81,held_s=hold,neighbor_motion_mm=float(np.max(np.linalg.norm(bq[h.object_bodies[1:],:3]-initial[h.object_bodies[1:],:3],axis=1))*1000))
 rows.append(row);body_frames.append(bq);q_frames.append(q);target_frames.append(canonical);contact_frames.append(other)
 if np.linalg.norm(bq[h.item,:3]-initial_stone)>.15:stop='stone_escaped';break
 if frame%50==0:print(tag,json.dumps(row),flush=True)
report=dict(side=a.side,mode=a.mode,passed=best_hold>=1.,stop=stop,seconds=h.time,wall_s=time.perf_counter()-wall,mass_kg=mass,friction=.9,particles=h.model.particle_count,initial_hand_fk_error_m=fk_error,initial_finger_distance_mm=(start_dist*1000).tolist(),fit=fit,max_lift_mm=max(x['lift_mm'] for x in rows),final_lift_mm=rows[-1]['lift_mm'],max_unsupported_hold_s=best_hold,max_target_overlap_mm=max(r['max_target_overlap_mm'] for r in rows),max_self_contact_N=max(r['self_contact_peak_N'] for r in rows),final_support_up_N=rows[-1]['support_up_N'],final_hand_up_N=rows[-1]['hand_up_N'],object_xml=str(xml.relative_to(ROOT)),initialization='mapped rigid generalized coordinates; zero initial velocities; no soft particles or object binding',source_motion='previous recorded actual joint motion, not the previous closed-loop controller',force_limits_Nm={'thumb':.2,'index':.1})
np.savez_compressed(OUT/(tag+'.npz'),time=[r['time_s'] for r in rows],body_q=body_frames,joint_q=q_frames,target=target_frames,body_names=h.model.body_label,phase=[r['phase'] for r in rows])
with (OUT/(tag+'.csv')).open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/(tag+'_contacts.json')).write_text(json.dumps(contact_frames))
(OUT/(tag+'_result.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

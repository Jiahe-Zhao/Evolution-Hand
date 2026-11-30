"""Measured rigid pebble replay and a bounded contact-distance retarget trial."""
from common import *
from scipy.optimize import least_squares
import argparse,csv,time
p=argparse.ArgumentParser();p.add_argument('--side',choices=['left','right'],default='left');p.add_argument('--mode',choices=['replay','retarget','constrained','force_gated','force_opposed','force_tracking'],default='replay');p.add_argument('--lift-mm',type=float,default=2.5);a=p.parse_args()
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
clearance_pairs=[blocking_pair]+([tuple(finger_geoms)] if a.mode in ['force_gated','force_opposed','force_tracking'] else [])+[(g,tray_geom) for g in skin_geoms.values()]
def clearances():
 return np.array([mujoco.mj_geomDistance(m,d,x,y,.05,np.zeros(6)) for x,y in clearance_pairs])
fit={}
open_q=seed.copy();close_q=seed.copy()
if a.mode in ['retarget','constrained','force_gated','force_opposed','force_tracking']:
 selected=np.concatenate(ids);lower=np.maximum(h.action_lower[selected],seed[selected]-.35);upper=np.minimum(h.action_upper[selected],seed[selected]+.35)
 def solve(goal):
  def residual(x):
   q=seed.copy();q[selected]=x;dist,pts=geometry(q)
   extra=[]
   if a.mode in ['force_opposed','force_tracking']:
    normals=(pts[:,3:]-pts[:,:3])/np.where(abs(dist)>1e-7,dist,1e-7)[:,None]
    desired=np.array([[0.,1.,0.],[0.,-1.,0.]])
    if a.side=='right':desired=desired@S
    extra=.004*(normals-desired).ravel()
   return np.r_[(dist-goal)*(10 if a.mode in ['force_opposed','force_tracking'] else 1),.00015*(x-seed[selected]),(40 if a.mode in ['force_opposed','force_tracking'] else 4)*np.minimum(clearances()-.0005,0),extra] if a.mode in ['constrained','force_gated','force_opposed','force_tracking'] else np.r_[dist-goal,.00015*(x-seed[selected])]
  res=least_squares(residual,np.clip(seed[selected],lower+1e-7,upper-1e-7),bounds=(lower,upper),diff_step=1e-4,max_nfev=300,gtol=1e-10,ftol=1e-10,xtol=1e-10)
  q=seed.copy();q[selected]=res.x
  dist=geometry(q)[0];clear=clearances()
  feasible=bool(np.max(abs(dist-goal))<.00005 and np.min(clear)>.00045)
  return q,dict(distance_mm=(dist*1000).tolist(),success=bool(res.success),geometric_feasible=feasible,optimizer_status=int(res.status),max_joint_change_rad=float(max(abs(res.x-seed[selected]))),min_clearance_mm=float(min(clear)*1000))
 open_q,fit['open']=solve(.0008);close_q,fit['close']=solve(-.00015)
 print('FIT',json.dumps(fit),flush=True)
 if a.mode in ['constrained','force_gated','force_opposed','force_tracking'] and not all(x['geometric_feasible'] for x in fit.values()):raise RuntimeError('Constrained pose search did not reach contact and clearance tolerances')
 if a.mode in ['force_gated','force_opposed','force_tracking']:
  strong_q,fit['strong']=solve(-.003)
  print('STRONG_FIT',json.dumps(fit['strong']),flush=True)
 qinit=q0.copy();qinit[h.action_indices]=open_q*h.signs;initialize(h,qinit)
else:qinit=q0
instrument(h)
initial=h.state.body_q.numpy().copy();initial_stone=initial[h.item,:3].copy();mass=float(h.model.body_mass.numpy()[h.item]);assert abs(mass-.05)<1e-6
period=.01;duration=2.5 if a.mode=='replay' else 8.0 if a.mode in ['force_gated','force_opposed','force_tracking'] else 4.2
rows=[];body_frames=[];q_frames=[];target_frames=[];contact_frames=[]
hold=0.;best_hold=0.;stop='completed';wall=time.perf_counter()
local_up=R.from_quat(h.orientation).inv().apply([0,0,1.])
# Wrist canonical translation axes are mirrored in asset space.
if a.side=='right':local_up=A@local_up
tracking_q=close_q.copy()
compression=np.zeros(2);last_load=np.zeros(2);filtered_load=np.zeros(2)
grip_ready_s=0.;lift_start=None;lift_elapsed=0.;command_lift=0.;lift_paused=False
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
 if a.mode in ['force_gated','force_opposed','force_tracking']:
  # Close slowly on measured target-stone load, before any upward wrist command.
  alpha=np.clip((t-.25)/.6,0,1);alpha=alpha*alpha*(3-2*alpha)
  canonical=open_q*(1-alpha)+close_q*alpha
  phase='settle' if t<.25 else 'close' if t<.85 else 'tighten'
  if t>=.85:
   proposal=np.clip(compression+.25*period*np.clip((.5-filtered_load)/.5,-1,1),0,1)
   trial=close_q.copy()
   for k,ix in enumerate(ids):trial[ix]+=(strong_q[ix]-close_q[ix])*proposal[k]
   geometry(trial)
   if min(clearances())>=.0001:compression=proposal
   for k,ix in enumerate(ids):canonical[ix]+=(strong_q[ix]-close_q[ix])*compression[k]
   # A friction-budget gate is a precondition, not proof of unsupported holding.
   if min(last_load)>=.35 and min(filtered_load)>=.35:grip_ready_s+=period
   else:grip_ready_s=0.
   if lift_start is None and grip_ready_s>=.2:lift_start=t
   if lift_start is not None:
    lift_paused=min(filtered_load)<.25
    if not lift_paused:lift_elapsed+=period
    frac=np.clip(lift_elapsed/2.,0,1);command_lift=(frac*frac*(3-2*frac))*a.lift_mm/1000
    phase='retighten' if lift_paused else 'lift' if frac<1 else 'hold'
   canonical[:3]+=local_up*command_lift
 if a.mode=='force_tracking' and t>=.85:
  if frame%5==0:
   # Re-estimate against the moving stone, rather than closing on its old pose.
   m,d=native_fk(h,h.state.joint_q.numpy())
   base=canonical.copy();base[selected]=tracking_q[selected]
   distance,_=geometry(base)
   goal=np.maximum(distance-.002*(5*period)*np.clip((.5-filtered_load)/.5,-1,1),-.004)
   lo=np.maximum(lower,base[selected]-.025);hi=np.minimum(upper,base[selected]+.025)
   def tracking_residual(x):
    trial=base.copy();trial[selected]=x;dist,_=geometry(trial)
    return np.r_[10*(dist-goal),40*np.minimum(clearances()-.0005,0),.001*(x-base[selected])]
   result=least_squares(tracking_residual,np.clip(base[selected],lo+1e-8,hi-1e-8),bounds=(lo,hi),diff_step=1e-4,max_nfev=25,gtol=1e-8,ftol=1e-8,xtol=1e-8)
   trial=base.copy();trial[selected]=result.x;geometry(trial)
   if min(clearances())>=.0001:tracking_q=trial
  canonical[selected]=tracking_q[selected]
 canonical=np.clip(canonical,h.action_lower,h.action_upper)
 h.set_targets(canonical);h.stone_impulse.zero_();h.stone_normal_impulse.zero_();h.advance(period)
 bq=h.state.body_q.numpy();q=h.state.joint_q.numpy()
 if not np.isfinite(bq).all() or not np.isfinite(q).all():stop='nonfinite';break
 f=h.stone_impulse.numpy()/period;normal=h.stone_normal_impulse.numpy()/period
 last_load=normal[:2].copy();filtered_load=.8*filtered_load+.2*last_load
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
 row=dict(commanded_lift_mm=command_lift*1000 if a.mode in ['force_gated','force_opposed','force_tracking'] else float(np.dot(canonical[:3]-open_q[:3],local_up)*1000),grip_ready_s=grip_ready_s,thumb_compression_fraction=float(compression[0]),index_compression_fraction=float(compression[1]),self_contact_peak_N=self_peak,self_contact_pair='|'.join(self_pair),max_finger_tracking_error_deg=float(np.max(np.abs(q[h.action_indices[6:]]*h.signs[6:]-canonical[6:]))*180/np.pi),max_target_overlap_mm=depth,external_support_normal_N=float(normal[3]),time_s=h.time,phase=phase,lift_mm=rise,thumb_N=float(normal[0]),index_N=float(normal[1]),other_hand_N=float(normal[2]),support_up_N=support,hand_up_N=up,weight_N=mass*9.81,held_s=hold,neighbor_motion_mm=float(np.max(np.linalg.norm(bq[h.object_bodies[1:],:3]-initial[h.object_bodies[1:],:3],axis=1))*1000))
 rows.append(row);body_frames.append(bq);q_frames.append(q);target_frames.append(canonical);contact_frames.append(other)
 if np.linalg.norm(bq[h.item,:3]-initial_stone)>.15:stop='stone_escaped';break
 if a.mode in ['force_gated','force_opposed','force_tracking'] and (depth>.8 or self_peak>1.):stop='contact_limit';break
 if a.mode in ['force_gated','force_opposed','force_tracking'] and lift_start is not None and t-lift_start>=4.:stop='completed_lift_hold';break
 if frame%50==0:print(tag,json.dumps(row),flush=True)
report=dict(lift_gate_started_s=lift_start,grip_gate_each_finger_N=.35,grip_gate_duration_s=.2,force_target_each_finger_N=.5,side=a.side,mode=a.mode,passed=best_hold>=1.,stop=stop,seconds=h.time,wall_s=time.perf_counter()-wall,mass_kg=mass,friction=.9,particles=h.model.particle_count,initial_hand_fk_error_m=fk_error,initial_finger_distance_mm=(start_dist*1000).tolist(),fit=fit,max_lift_mm=max(x['lift_mm'] for x in rows),final_lift_mm=rows[-1]['lift_mm'],max_unsupported_hold_s=best_hold,max_target_overlap_mm=max(r['max_target_overlap_mm'] for r in rows),max_self_contact_N=max(r['self_contact_peak_N'] for r in rows),final_support_up_N=rows[-1]['support_up_N'],final_hand_up_N=rows[-1]['hand_up_N'],object_xml=str(xml.relative_to(ROOT)),initialization='mapped rigid generalized coordinates; zero initial velocities; no soft particles or object binding',source_motion=('previous recorded actual joint motion, not the previous closed-loop controller' if a.mode=='replay' else 'new force-gated controller initialized from prior rigid coordinates' if a.mode in ['force_gated','force_opposed','force_tracking'] else 'new geometric pose retargeting initialized from prior rigid coordinates'),force_limits_Nm={'thumb':.2,'index':.1})
np.savez_compressed(OUT/(tag+'.npz'),time=[r['time_s'] for r in rows],body_q=body_frames,joint_q=q_frames,target=target_frames,body_names=h.model.body_label,phase=[r['phase'] for r in rows])
with (OUT/(tag+'.csv')).open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/(tag+'_contacts.json')).write_text(json.dumps(contact_frames))
(OUT/(tag+'_result.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

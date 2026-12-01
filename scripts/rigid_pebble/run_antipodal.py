"""Physics validation of two opposing pad patches; no object attachment."""
from antipodal_plan import PinchPlanner
from common import *
from scipy.optimize import least_squares
import argparse,csv,time
ap=argparse.ArgumentParser();ap.add_argument('--side',choices=['left','right'],default='left');ap.add_argument('--lift-mm',type=float,default=10.);ap.add_argument('--lift-seconds',type=float,default=1.);ap.add_argument('--hand-friction',type=float,default=.9);ap.add_argument('--grip-target',type=float,default=.5);ap.add_argument('--run-label',default='');ap.add_argument('--post-gate-seconds',type=float,default=4.);ap.add_argument('--maintain-force',type=float,default=.25);ap.add_argument('--plan-name',default='front_edge');ap.add_argument('--solver-profile',choices=['base','elliptic10'],default='base');ap.add_argument('--max-indent-mm',type=float,default=2.);a=ap.parse_args()
gate_force=max(.35,.7*a.grip_target)
tag=a.side+f'_antipodal_{a.lift_mm:g}mm'
if a.hand_friction!=.9:tag+=f'_mu{a.hand_friction:g}'
if a.grip_target!=.5:tag+=f'_grip{a.grip_target:g}'
if a.run_label:tag+='_'+a.run_label
plan=json.loads((ASSETS/('antipodal_'+a.plan_name+'_'+a.side+'.json')).read_text())
if not plan['feasible']:raise RuntimeError('No geometrically feasible opposing-pad plan')
h,_,xml=build(a.side);source=np.load(ASSETS/'recorded_rigid_motion.npz');q0=remap_q(h,source['initial_q'])
mu=h.model.shape_material_mu.numpy();bodies=h.model.shape_body.numpy();mu[(bodies>=0)&(bodies<h.hand_body_count)]=a.hand_friction;h.model.shape_material_mu.assign(mu);h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
if a.solver_profile=='elliptic10':
 h.rigid=newton.solvers.SolverMuJoCo(h.model,use_mujoco_cpu=False,use_mujoco_contacts=True,iterations=40,nconmax=4096,njmax=8192,integrator='implicitfast',cone='elliptic',impratio=10.)
 h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
p=PinchPlanner(h,q0);p.pad=np.array(plan['pad_local']);p.normal=np.array(plan['pad_normal_local'])
canonical=np.array(plan['q']);base=canonical.copy();q0[h.action_indices]=canonical*h.signs;initialize(h,q0)
caps=h.caps.numpy()
for k,n in enumerate(h.action_names):
 if n in p.finger_names[:5]:caps[h.action_indices[k]]=.2
 if n in p.finger_names[5:]:caps[h.action_indices[k]]=.1
h.caps.assign(caps);instrument(h)
sb=h.model.shape_body.numpy();stone0=h.state.body_q.numpy()[h.item].copy();mass=float(h.model.body_mass.numpy()[h.item])
patch=np.array(plan['patch_local']);normal=np.array(plan['normal_local'])
indent=np.full(2,-.0008);filtered=np.zeros(2);last=np.zeros(2);ready=0.;lift_start=None;lift_elapsed=0.;lift=0.;lift_ref=None
up=R.from_quat(h.orientation).inv().apply([0.,0.,1.])
if a.side=='right':up=A@up
rows=[];bframes=[];qframes=[];targets=[];contacts=[];held=0.;best=0.;stop='time_limit';wall=time.perf_counter()
for frame in range(max(1000,int((a.post_gate_seconds+10)*100))):
 t=frame*.01
 if frame>=25 and frame%5==0:
  delta=.0015*.05*np.clip((a.grip_target-filtered)/a.grip_target,-1,1)
  for k in range(2):
   if filtered[k]>filtered[1-k]+.10:delta[k]=min(delta[k],0.)
  indent=np.clip(indent+delta,-.001,a.max_indent_mm/1000)
 if min(last)>=gate_force and min(filtered)>=gate_force:ready+=.01
 else:ready=0.
 if lift_start is None and ready>=.2:
  lift_start=t;lift_ref=h.state.body_q.numpy()[h.item].copy()
 if lift_start is not None and min(filtered)>=a.maintain_force:
  lift_elapsed+=.01;u=min(1.,lift_elapsed/a.lift_seconds);lift=a.lift_mm/1000*u*u*(3-2*u)
 phase='settle' if frame<25 else 'tighten' if lift_start is None else 'retighten' if min(filtered)<a.maintain_force else 'lift' if lift_elapsed<a.lift_seconds else 'hold'
 canonical[:6]=base[:6];canonical[:3]+=up*lift
 if frame%5==0:
  p.m,p.d=native_fk(h,h.state.joint_q.numpy())
  pose=h.state.body_q.numpy()[h.item].copy() if lift_ref is None else lift_ref.copy()
  if lift_ref is not None:pose[:3]+=np.array([0,0,lift])
  r=R.from_quat(pose[3:]).as_matrix();world_patch=patch@r.T+pose[:3];world_normal=normal@r.T
  if plan.get('horizontal_press',False):
   world_normal[:,2]=0.;world_normal/=np.linalg.norm(world_normal,axis=1)[:,None]
  desired=world_patch-indent[:,None]*world_normal
  old=canonical.copy();lo=np.maximum(h.action_lower[p.finger],old[p.finger]-.04);hi=np.minimum(h.action_upper[p.finger],old[p.finger]+.04)
  def objective(x):
   trial=old.copy();trial[p.finger]=x;points,normals=p.forward(trial)
   return np.r_[6*(points-desired).ravel(),.015*(normals+world_normal).ravel(),30*np.minimum(p.gaps()-.0003,0),.0003*(x-old[p.finger])]
  res=least_squares(objective,np.clip(old[p.finger],lo+1e-8,hi-1e-8),bounds=(lo,hi),diff_step=1e-4,max_nfev=35,gtol=1e-8,ftol=1e-8,xtol=1e-8)
  trial=old.copy();trial[p.finger]=res.x;p.forward(trial)
  if min(p.gaps())>.0001:canonical=trial
 canonical=np.clip(canonical,h.action_lower,h.action_upper)
 drive=canonical.copy()
 h.set_targets(drive);h.stone_impulse.zero_();h.stone_normal_impulse.zero_();h.advance(.01)
 bq=h.state.body_q.numpy();q=h.state.joint_q.numpy()
 if not np.isfinite(bq).all() or not np.isfinite(q).all():stop='nonfinite';break
 f=h.stone_impulse.numpy()/.01;loads=h.stone_normal_impulse.numpy()/.01
 last=loads[:2].copy();filtered=.8*filtered+.2*last
 rise=float((bq[h.item,2]-stone0[2])*1000);lateral=float(np.linalg.norm(bq[h.item,:2]-stone0[:2])*1000)
 qualified=rise>=2 and loads[3]<.02 and min(loads[:2])>.02
 held=held+.01 if qualified else 0.;best=max(best,held)
 rec=h.contact_records();depth=0.;self_force=0.;self_pair='';events=[];pad_angles=[[],[]];pad_z=[[],[]];surface_n=[[],[]]
 distances=h.rigid.mjw_data.contact.dist.numpy()
 for j,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
  x,y=sb[s0],sb[s1];mag=float(np.linalg.norm(rec['force_on_shape0_world_N'][j]))
  if 0<=x<h.hand_body_count and 0<=y<h.hand_body_count and mag>self_force:self_force=mag;self_pair=h.body_names[x]+'|'+h.body_names[y]
  if h.item not in [x,y] or mag<.001:continue
  depth=max(depth,max(0.,-float(distances[j]))*1000)
  force=rec['force_on_shape0_world_N'][j]*(1 if x==h.item else -1);body=y if x==h.item else x
  group=0 if body==h.thumb else 1 if body==h.index else 2 if 0<=body<h.hand_body_count else 3
  point=rec['point_on_shape0_world_m'][j];outward=rec['normal_world'][j]*(-1 if x==h.item else 1);events.append(np.r_[point,force,group,outward].tolist())
  if group<2:
   surface_n[group].append(R.from_quat(bq[body,3:]).inv().apply(outward));local=R.from_quat(bq[body,3:]).inv().apply(point-bq[body,:3]);pad_angles[group].append(float(np.rad2deg(np.arctan2(local[0],local[1]))));pad_z[group].append(float(local[2]/p.length[group]))
 lateral_force=float(np.linalg.norm(f[:2,:2].sum(0)));horizontal_cos=float(np.dot(f[0,:2],f[1,:2])/max(1e-12,np.linalg.norm(f[0,:2])*np.linalg.norm(f[1,:2])))
 com_world=bq[h.item,:3]+R.from_quat(bq[h.item,3:]).apply(h.model.body_com.numpy()[h.item]);torque=np.zeros(3)
 for event in events:
  if event[6]<3:torque+=np.cross(np.array(event[:3])-com_world,np.array(event[3:6]))
 row=dict(hand_torque_about_com_Nm=float(np.linalg.norm(torque)),hand_torque_com_x_Nm=float(torque[0]),hand_torque_com_y_Nm=float(torque[1]),hand_torque_com_z_Nm=float(torque[2]),wrist_position_tracking_error_mm=float(np.linalg.norm(q[h.action_indices[:3]]*h.signs[:3]-canonical[:3])*1000),thumb_surface_normal_y=float(np.mean(surface_n[0],axis=0)[1]) if surface_n[0] else 0.,thumb_surface_normal_z=float(np.mean(surface_n[0],axis=0)[2]) if surface_n[0] else 0.,index_surface_normal_y=float(np.mean(surface_n[1],axis=0)[1]) if surface_n[1] else 0.,index_surface_normal_z=float(np.mean(surface_n[1],axis=0)[2]) if surface_n[1] else 0.,time_s=h.time,phase=phase,thumb_N=float(loads[0]),index_N=float(loads[1]),other_hand_N=float(loads[2]),hand_up_N=float(f[:3,2].sum()),support_up_N=float(f[3,2]),external_support_normal_N=float(loads[3]),weight_N=mass*9.81,lift_mm=rise,lateral_mm=lateral,commanded_lift_mm=lift*1000,grip_ready_s=ready,held_s=held,net_horizontal_force_N=lateral_force,horizontal_force_cos=horizontal_cos,self_contact_peak_N=self_force,self_contact_pair=self_pair,max_target_overlap_mm=depth,thumb_indent_mm=float(indent[0]*1000),index_indent_mm=float(indent[1]*1000),thumb_pad_angle_deg=float(np.mean(pad_angles[0])) if pad_angles[0] else 0.,index_pad_angle_deg=float(np.mean(pad_angles[1])) if pad_angles[1] else 0.,thumb_contact_axial_fraction=float(np.mean(pad_z[0])) if pad_z[0] else 0.,index_contact_axial_fraction=float(np.mean(pad_z[1])) if pad_z[1] else 0.)
 rows.append(row);bframes.append(bq);qframes.append(q);targets.append(drive.copy());contacts.append(events)
 if frame%50==0:print(tag,json.dumps(row),flush=True)
 if self_force>1. or depth>.8:stop='contact_limit';break
 if lateral>20:stop='stone_slid_20mm';break
 if lift_start is not None and t-lift_start>=a.post_gate_seconds:stop='lift_trial_ended';break
if lift_start is None and stop=='time_limit':stop='grip_not_ready'
live_friction=h.rigid.mjw_data.contact.friction.numpy()
active_mu=[]
for j,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
 if h.item in [sb[s0],sb[s1]] and any(0<=b<h.hand_body_count for b in [sb[s0],sb[s1]]):active_mu.append(float(live_friction.reshape(-1,5)[j,0]))
report=dict(max_target_indent_mm=a.max_indent_mm,plan_name=a.plan_name,solver_profile=a.solver_profile,post_gate_seconds=a.post_gate_seconds,maintain_force_N=a.maintain_force,live_hand_stone_friction=sorted(set(active_mu)),gravity_compensation=False,requested_lift_mm=a.lift_mm,lift_duration_s=a.lift_seconds,side=a.side,mode='antipodal',passed=best>=1.,stop=stop,seconds=h.time,wall_s=time.perf_counter()-wall,object_xml=str(xml.relative_to(ROOT)),mass_kg=mass,friction=.9,hand_friction=a.hand_friction,particles=h.model.particle_count,lift_gate_started_s=lift_start,max_unsupported_hold_s=best,max_lift_mm=max(r['lift_mm'] for r in rows),max_lateral_mm=max(r['lateral_mm'] for r in rows),max_thumb_N=max(r['thumb_N'] for r in rows),max_index_N=max(r['index_N'] for r in rows),max_self_contact_N=max(r['self_contact_peak_N'] for r in rows),max_target_overlap_mm=max(r['max_target_overlap_mm'] for r in rows),grip_target_each_finger_N=a.grip_target,grip_gate_each_finger_N=gate_force,grip_gate_duration_s=.2,force_limits_Nm={'thumb':.2,'index':.1},plan=plan['chosen'],contact_policy='two fixed stone-body surface patches; anatomical palmar pad region; simulator stone pose before lift, frozen lifted reference after gate')
np.savez_compressed(OUT/(tag+'.npz'),time=[r['time_s'] for r in rows],body_q=bframes,joint_q=qframes,target=targets,body_names=h.model.body_label,phase=[r['phase'] for r in rows])
with (OUT/(tag+'.csv')).open('w') as file:w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/(tag+'_contacts.json')).write_text(json.dumps(contacts));(OUT/(tag+'_result.json')).write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(report),flush=True)

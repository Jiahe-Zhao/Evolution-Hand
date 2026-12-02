"""Physics validation of two opposing pad patches; no object attachment."""
from antipodal_plan import PinchPlanner
from common import *
from scipy.optimize import least_squares
from hold_safety import StoneClearance, DepthGuard
import argparse,csv,time
ap=argparse.ArgumentParser();ap.add_argument('--side',choices=['left','right'],default='left');ap.add_argument('--lift-mm',type=float,default=10.);ap.add_argument('--lift-seconds',type=float,default=1.);ap.add_argument('--hand-friction',type=float,default=.9);ap.add_argument('--grip-target',type=float,default=.5);ap.add_argument('--run-label',default='');ap.add_argument('--post-gate-seconds',type=float,default=4.);ap.add_argument('--maintain-force',type=float,default=.25);ap.add_argument('--plan-name',default='front_edge');ap.add_argument('--solver-profile',choices=['base','elliptic10','elliptic100'],default='base');ap.add_argument('--max-indent-mm',type=float,default=2.);ap.add_argument('--stationary-hold',action='store_true');ap.add_argument('--freeze-clearance-mm',type=float,default=3.);ap.add_argument('--hold-seconds',type=float,default=10.);ap.add_argument('--stone-dx-mm',type=float,default=0.);ap.add_argument('--stone-dy-mm',type=float,default=0.);ap.add_argument('--stone-yaw-deg',type=float,default=0.);ap.add_argument('--guard-trigger-mm',type=float,default=.74);ap.add_argument('--guard-release-mm',type=float,default=.70);ap.add_argument('--closure-rate-mm-s',type=float,default=1.5);ap.add_argument('--carry-seconds',type=float,default=2.);ap.set_defaults(grip_target=.75,lift_seconds=4.,post_gate_seconds=30.,maintain_force=.525,max_indent_mm=4.,stationary_hold=True,solver_profile='elliptic100',guard_trigger_mm=.72,guard_release_mm=.68,closure_rate_mm_s=.5,plan_name='com0');ap.add_argument("--place-offset-x-mm",type=float,default=0.);ap.add_argument("--place-offset-y-mm",type=float,default=0.);a=ap.parse_args()
gate_force=max(.35,.7*a.grip_target)
tag=a.side+'_transfer_'+(a.run_label or 'trial')
plan=json.loads((ASSETS/('antipodal_'+a.plan_name+'_'+a.side+'.json')).read_text())
if not plan['feasible']:raise RuntimeError('No geometrically feasible opposing-pad plan')
h,_,xml=build(a.side,ASSETS/'object_transfer_50g.xml');source=np.load(ASSETS/'recorded_rigid_motion.npz');q0=remap_q(h,source['initial_q'])
mu=h.model.shape_material_mu.numpy();bodies=h.model.shape_body.numpy();mu[(bodies>=0)&(bodies<h.hand_body_count)]=a.hand_friction;h.model.shape_material_mu.assign(mu);h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
if a.solver_profile in ('elliptic10','elliptic100'):
 h.rigid=newton.solvers.SolverMuJoCo(h.model,use_mujoco_cpu=False,use_mujoco_contacts=True,iterations=40,nconmax=4096,njmax=8192,integrator='implicitfast',cone='elliptic',impratio=100. if a.solver_profile=='elliptic100' else 10.)
 h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
p=PinchPlanner(h,q0);p.pad=np.array(plan['pad_local']);p.normal=np.array(plan['pad_normal_local'])
canonical=np.array(plan['q']);base=canonical.copy();q0[h.action_indices]=canonical*h.signs
# Perturb only the object free joint before reset; hand and controller unchanged.
if any([a.stone_dx_mm,a.stone_dy_mm,a.stone_yaw_deg]):
 item_joint=int(np.flatnonzero(h.model.joint_child.numpy()==h.item)[0]);starts=h.model.joint_q_start.numpy();j=int(starts[item_joint])
 if int(starts[item_joint+1])-j!=7:raise ValueError('Expected stone free joint with seven coordinates')
 mirror=1. if a.side=='left' else -1.
 q0[j:j+3]+=np.array([a.stone_dx_mm,mirror*a.stone_dy_mm,0.])/1000
 q0[j+3:j+7]=(R.from_euler('z',mirror*a.stone_yaw_deg,degrees=True)*R.from_quat(q0[j+3:j+7])).as_quat()
initialize(h,q0)
caps=h.caps.numpy()
for k,n in enumerate(h.action_names):
 if n in p.finger_names[:5]:caps[h.action_indices[k]]=.2
 if n in p.finger_names[5:]:caps[h.action_indices[k]]=.1
h.caps.assign(caps);instrument(h)
sb=h.model.shape_body.numpy();stone0=h.state.body_q.numpy()[h.item].copy();mass=float(h.model.body_mass.numpy()[h.item])
patch=np.array(plan['patch_local']);normal=np.array(plan['normal_local'])
clearance=StoneClearance(xml);depth_guard=DepthGuard(a.guard_trigger_mm,a.guard_release_mm);clear_ready=0.;freeze_clearance=None
indent=np.full(2,-.0008);filtered=np.zeros(2);last=np.zeros(2);ready=0.;lift_start=None;lift_elapsed=0.;lift=0.;lift_ref=None
hold_patch_world=None;hold_normals_world=None;freeze_time=None;freeze_pose=None;freeze_wrist=None;freeze_height=None;hold_force_floor=None;slip_bonus=np.zeros(2);stationary_held=0.;stationary_best=0.;last_height=None;down_speed=0.;last_depth=0.
up=R.from_quat(h.orientation).inv().apply([0.,0.,1.])
if a.side=='right':up=A@up
motion_phase=None;motion_elapsed=0.;motion_shift=np.zeros(3);carry_vector=None;release_shift=None
last_support=0.;support_ready=0.;release_ready=0.;settled=0.;carry_bad=0.;carry_clean=True;events_phase=[];passed_transfer=False
release_pad_z=None;withdrawal=0.;last_item_pos=stone0[:3].copy();goal_xy=stone0[:2]+[.05,0.]
def world_to_wrist(v):
 out=R.from_quat(h.orientation).inv().apply(v)
 return A@out if a.side=='right' else out
def smooth(u):
 u=np.clip(u,0,1);return u*u*(3-2*u)
rows=[];bframes=[];qframes=[];targets=[];contacts=[];held=0.;best=0.;stop='time_limit';wall=time.perf_counter()
for frame in range(max(1000,int((a.post_gate_seconds+10)*100))):
 t=frame*.01
 previous_command=canonical.copy();previous_shift=motion_shift.copy();previous_elapsed=motion_elapsed
 guard_active=depth_guard.update(last_depth)
 if frame>=25 and frame%5==0:
  target_force=np.full(2,a.grip_target) if freeze_time is None else hold_force_floor
  delta=(a.closure_rate_mm_s/1000)*.05*np.clip((target_force-filtered)/target_force,-1,1)
  if freeze_time is not None and motion_phase=='carry':
   if freeze_height-h.state.body_q.numpy()[h.item,2]>.00005 and down_speed>.00005 and not guard_active:
    extra=np.minimum(.00001,.0004-slip_bonus);delta+=extra;slip_bonus+=extra
  if motion_phase in ('release','retract','settle'):delta=np.full(2,-.0005*.05) if motion_phase=='release' else np.zeros(2)
  delta=depth_guard.limit_closure(delta) if motion_phase not in ('retract','settle') else delta
  for k in range(2):
   if filtered[k]>filtered[1-k]+.10:delta[k]=min(delta[k],0.)
  indent=np.clip(indent+delta,-.006 if motion_phase in ('release','retract','settle') else -.001,a.max_indent_mm/1000)
 if min(last)>=gate_force and min(filtered)>=gate_force:ready+=.01
 else:ready=0.
 if lift_start is None and ready>=.2:
  lift_start=t;lift_ref=h.state.body_q.numpy()[h.item].copy()
 if lift_start is not None and freeze_time is None and min(filtered)>=a.maintain_force and not guard_active:
  lift_elapsed+=.01;u=min(1.,lift_elapsed/a.lift_seconds);lift=a.lift_mm/1000*u*u*(3-2*u)
 phase='settle' if frame<25 else 'tighten' if lift_start is None else 'retighten' if min(filtered)<a.maintain_force else 'lift' if lift_elapsed<a.lift_seconds else 'hold'
 if guard_active:phase='depth_relief'
 canonical[:6]=base[:6];canonical[:3]+=up*lift
 if freeze_time is not None:canonical[:6]=freeze_wrist;phase='depth_relief' if guard_active else 'stationary_hold'
 if motion_phase is not None:
  if motion_phase=='carry':
   if not guard_active and min(filtered)>=a.maintain_force:motion_elapsed+=.01
   motion_shift[:2]=carry_vector*smooth(motion_elapsed/a.carry_seconds)
  elif motion_phase=='lower':
   if not guard_active and last_support<.25:motion_shift[2]=max(-.012,motion_shift[2]-.002*.01)
  elif motion_phase=='retract':
   motion_elapsed+=.01;motion_shift=release_shift+np.array([0,0,.025*smooth(motion_elapsed/1.5)])
  canonical[:6]=freeze_wrist;canonical[:3]+=world_to_wrist(motion_shift);phase=motion_phase
 if frame%5==0:
  p.m,p.d=native_fk(h,h.state.joint_q.numpy())
  pose=h.state.body_q.numpy()[h.item].copy() if lift_ref is None else lift_ref.copy()
  if lift_ref is not None:pose[:3]+=np.array([0,0,lift])
  r=R.from_quat(pose[3:]).as_matrix();world_patch=patch@r.T+pose[:3];world_normal=normal@r.T
  if freeze_time is not None:world_patch=hold_patch_world.copy()+motion_shift;world_normal=hold_normals_world.copy()
  if plan.get('horizontal_press',False):
   world_normal[:,2]=0.;world_normal/=np.linalg.norm(world_normal,axis=1)[:,None]
  desired=world_patch-indent[:,None]*world_normal
  old=canonical.copy();lo=np.maximum(h.action_lower[p.finger],old[p.finger]-.04);hi=np.minimum(h.action_upper[p.finger],old[p.finger]+.04)
  def objective(x):
   trial=old.copy();trial[p.finger]=x;points,normals=p.forward(trial)
   return np.r_[6*(points-desired).ravel(),.015*(normals+world_normal).ravel(),30*np.minimum(p.gaps()-.0003,0),.0003*(x-old[p.finger])]
  res=least_squares(objective,np.clip(old[p.finger],lo+1e-8,hi-1e-8),bounds=(lo,hi),diff_step=1e-4,max_nfev=35,gtol=1e-8,ftol=1e-8,xtol=1e-8)
  trial=old.copy();trial[p.finger]=res.x;p.forward(trial)
  # Validate intermediate target configurations, not just the IK endpoint.
  path_safe=True
  for alpha in [.25,.5,.75,1.]:
   p.forward(old+alpha*(trial-old))
   if min(p.gaps())<=.0001:path_safe=False;break
  if path_safe:canonical=trial
  p.forward(canonical)
  planned_min_gap_mm=float(min(p.gaps())*1000)
 canonical=np.clip(canonical,h.action_lower,h.action_upper)
 # A task wrist update must pass the same sampled whole-hand clearance checks.
 if motion_phase is not None:
  full_safe=True
  for alpha in [.25,.5,.75,1.]:
   p.forward(previous_command+alpha*(canonical-previous_command))
   if min(p.gaps())<=.0001:full_safe=False;break
  if not full_safe:canonical=previous_command;motion_shift=previous_shift;motion_elapsed=previous_elapsed
  p.forward(canonical);planned_min_gap_mm=float(min(p.gaps())*1000)
 drive=canonical.copy()
 h.set_targets(drive);h.stone_impulse.zero_();h.stone_normal_impulse.zero_();h.advance(.01)
 bq=h.state.body_q.numpy();q=h.state.joint_q.numpy()
 if not np.isfinite(bq).all() or not np.isfinite(q).all():stop='nonfinite';break
 f=h.stone_impulse.numpy()/.01;loads=h.stone_normal_impulse.numpy()/.01
 last=loads[:2].copy();filtered=.8*filtered+.2*last
 rise=float((bq[h.item,2]-stone0[2])*1000);lateral=float(np.linalg.norm(bq[h.item,:2]-stone0[:2])*1000)
 bottom_clearance=clearance.mm(bq[h.item])
 qualified=rise>=2 and bottom_clearance>0 and loads[3]<.02 and min(loads[:2])>.02
 clear_ready=clear_ready+.01 if qualified and bottom_clearance>=a.freeze_clearance_mm else 0.
 held=held+.01 if qualified else 0.;best=max(best,held)
 if last_height is not None:down_speed=.8*down_speed+.2*(last_height-bq[h.item,2])/.01
 last_height=float(bq[h.item,2])
 if a.stationary_hold and freeze_time is None and clear_ready>=.10 and not guard_active:
  freeze_clearance=bottom_clearance;freeze_time=h.time;freeze_pose=bq[h.item].copy();freeze_wrist=canonical[:6].copy();freeze_height=float(bq[h.item,2]);hold_force_floor=np.clip(np.maximum(filtered,a.grip_target),a.grip_target,.85);hold_points,_=p.forward(canonical);hold_patch_world=hold_points+indent[:,None]*world_normal;hold_normals_world=world_normal.copy()
 if freeze_time is not None and motion_phase is None:
  motion_phase='carry';motion_elapsed=0.;carry_vector=goal_xy+np.array([a.place_offset_x_mm,a.place_offset_y_mm])/1000-bq[h.item,:2];events_phase.append({'time_s':h.time,'phase':'carry'})
 if freeze_time is not None and h.time>freeze_time:stationary_held=stationary_held+.01 if qualified else 0.;stationary_best=max(stationary_best,stationary_held)
 rec=h.contact_records();depth=0.;self_force=0.;hand_environment_force=0.;self_pair='';events=[];pad_angles=[[],[]];pad_z=[[],[]];surface_n=[[],[]]
 distances=h.rigid.mjw_data.contact.dist.numpy()
 for j,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
  x,y=sb[s0],sb[s1];mag=float(np.linalg.norm(rec['force_on_shape0_world_N'][j]))
  if 0<=x<h.hand_body_count and 0<=y<h.hand_body_count and mag>self_force:self_force=mag;self_pair=h.body_names[x]+'|'+h.body_names[y]
  if h.item not in [x,y] and ((0<=x<h.hand_body_count) != (0<=y<h.hand_body_count)):hand_environment_force=max(hand_environment_force,mag)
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
 last_depth=depth
 last_support=float(loads[3]);goal_error=float(np.linalg.norm(bq[h.item,:2]-goal_xy)*1000)
 item_speed=float(np.linalg.norm(bq[h.item,:3]-last_item_pos)/.01);last_item_pos=bq[h.item,:3].copy()
 pad_z_actual=np.array([(R.from_quat(bq[j,3:]).apply(p.pad[k])+bq[j,:3])[2] for k,j in enumerate(p.nb)])
 if release_pad_z is not None:withdrawal=float((pad_z_actual.mean()-release_pad_z)*1000)
 world_vertices=R.from_quat(bq[h.item,3:]).apply(clearance.vertices)+bq[h.item,:3]
 inside_goal=bool(np.all(np.abs(world_vertices[:,:2]-goal_xy)<=.015))
 if motion_phase=='carry':
  bad=bottom_clearance<=0 or loads[3]>=.02 or min(loads[:2])<=.02
  carry_bad=carry_bad+.01 if bad else 0.
  if bad:carry_clean=False
  if motion_elapsed>=a.carry_seconds and goal_error<5 and not bad:
   motion_phase='lower';motion_elapsed=0.;events_phase.append({'time_s':h.time,'phase':'lower'})
 elif motion_phase=='lower':
  support_ready=support_ready+.01 if loads[3]>=.25 and bottom_clearance<.3 and goal_error<5 else 0.
  if support_ready>=.1:
   motion_phase='release';events_phase.append({'time_s':h.time,'phase':'release'})
 elif motion_phase=='release':
  release_ready=release_ready+.01 if sum(loads[:3])<.02 and loads[3]>.25 else 0.
  if release_ready>=.2:
   release_shift=motion_shift.copy();release_pad_z=float(pad_z_actual.mean());motion_phase='retract';motion_elapsed=0.;events_phase.append({'time_s':h.time,'phase':'retract'})
 elif motion_phase=='retract' and motion_elapsed>=1.5:
  motion_phase='settle';events_phase.append({'time_s':h.time,'phase':'settle'})
 elif motion_phase=='settle':
  settled=settled+.01 if inside_goal and goal_error<5 and sum(loads[:3])<.02 and loads[3]>.25 and withdrawal>20 and item_speed<.003 else 0.
  if settled>=1.:passed_transfer=True
 row=dict(hand_environment_peak_N=hand_environment_force,goal_error_mm=goal_error,inside_goal=inside_goal,withdrawal_mm=withdrawal,item_speed_m_s=item_speed,carry_elapsed_s=motion_elapsed,settled_s=settled,transfer_shift_x_mm=float(motion_shift[0]*1000),transfer_shift_z_mm=float(motion_shift[2]*1000),planned_min_gap_mm=planned_min_gap_mm,bottom_clearance_mm=bottom_clearance,clearance_ready_s=clear_ready,depth_guard_active=guard_active,stationary_held_s=stationary_held,downward_speed_mm_s=float(down_speed*1000),slip_extra_mm=float(max(slip_bonus)*1000),wrist_frozen=freeze_time is not None,hand_torque_about_com_Nm=float(np.linalg.norm(torque)),hand_torque_com_x_Nm=float(torque[0]),hand_torque_com_y_Nm=float(torque[1]),hand_torque_com_z_Nm=float(torque[2]),wrist_position_tracking_error_mm=float(np.linalg.norm(q[h.action_indices[:3]]*h.signs[:3]-canonical[:3])*1000),thumb_surface_normal_y=float(np.mean(surface_n[0],axis=0)[1]) if surface_n[0] else 0.,thumb_surface_normal_z=float(np.mean(surface_n[0],axis=0)[2]) if surface_n[0] else 0.,index_surface_normal_y=float(np.mean(surface_n[1],axis=0)[1]) if surface_n[1] else 0.,index_surface_normal_z=float(np.mean(surface_n[1],axis=0)[2]) if surface_n[1] else 0.,time_s=h.time,phase=phase,thumb_N=float(loads[0]),index_N=float(loads[1]),other_hand_N=float(loads[2]),hand_up_N=float(f[:3,2].sum()),support_up_N=float(f[3,2]),external_support_normal_N=float(loads[3]),weight_N=mass*9.81,lift_mm=rise,lateral_mm=lateral,commanded_lift_mm=lift*1000,grip_ready_s=ready,held_s=held,net_horizontal_force_N=lateral_force,horizontal_force_cos=horizontal_cos,self_contact_peak_N=self_force,self_contact_pair=self_pair,max_target_overlap_mm=depth,thumb_indent_mm=float(indent[0]*1000),index_indent_mm=float(indent[1]*1000),thumb_pad_angle_deg=float(np.mean(pad_angles[0])) if pad_angles[0] else 0.,index_pad_angle_deg=float(np.mean(pad_angles[1])) if pad_angles[1] else 0.,thumb_contact_axial_fraction=float(np.mean(pad_z[0])) if pad_z[0] else 0.,index_contact_axial_fraction=float(np.mean(pad_z[1])) if pad_z[1] else 0.)
 rows.append(row);bframes.append(bq);qframes.append(q);targets.append(drive.copy());contacts.append(events)
 if frame%50==0:print(tag,json.dumps(row),flush=True)
 if hand_environment_force>1.:stop='hand_environment_contact';break
 if self_force>1. or depth>.8:stop='contact_limit';break
 if lateral>80 or abs(bq[h.item,1]-stone0[1])>.02:stop='outside_transfer_workspace';break
 if carry_bad>.05:stop='carry_contact_lost';break
 if passed_transfer:stop='transfer_complete';break
 if lift_start is not None and t-lift_start>=a.post_gate_seconds:stop='lift_trial_ended';break
if lift_start is None and stop=='time_limit':stop='grip_not_ready'
live_friction=h.rigid.mjw_data.contact.friction.numpy()
active_mu=[]
for j,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
 if h.item in [sb[s0],sb[s1]] and any(0<=b<h.hand_body_count for b in [sb[s0],sb[s1]]):active_mu.append(float(live_friction.reshape(-1,5)[j,0]))
report=dict(task='pick_transfer_place_release',goal_xy_m=goal_xy.tolist(),requested_transfer_mm=50.,placement_offset_world_mm=[a.place_offset_x_mm,a.place_offset_y_mm],actual_final_dx_mm=float((bq[h.item,0]-stone0[0])*1000),goal_error_mm=goal_error,final_withdrawal_mm=withdrawal,final_inside_goal=inside_goal,carry_clean=carry_clean,phase_events=events_phase,guard_trigger_mm=a.guard_trigger_mm,guard_release_mm=a.guard_release_mm,closure_rate_mm_s=a.closure_rate_mm_s,planner_collision_version='all_skin_pairs_v1',planner_self_pair_count=len(p.self_clear_pairs),planner_self_pairs=p.self_clear_names,initial_object_pose_xyzw=stone0.tolist(),requested_hold_seconds=a.hold_seconds,initial_stone_offset_canonical_mm=[a.stone_dx_mm,a.stone_dy_mm],initial_stone_yaw_canonical_deg=a.stone_yaw_deg,safety_version='clearance_depth_v1',freeze_clearance_threshold_mm=a.freeze_clearance_mm,freeze_actual_clearance_mm=freeze_clearance,max_bottom_clearance_mm=max(r['bottom_clearance_mm'] for r in rows),depth_guard_samples=sum(r['depth_guard_active'] for r in rows),stationary_hold_requested=a.stationary_hold,wrist_freeze_time_s=freeze_time,max_stationary_hold_s=stationary_best,hold_force_floor_N=None if hold_force_floor is None else hold_force_floor.tolist(),max_target_indent_mm=a.max_indent_mm,plan_name=a.plan_name,solver_profile=a.solver_profile,post_gate_seconds=a.post_gate_seconds,maintain_force_N=a.maintain_force,live_hand_stone_friction=sorted(set(active_mu)),gravity_compensation=False,requested_lift_mm=a.lift_mm,lift_duration_s=a.lift_seconds,side=a.side,mode='antipodal',passed=bool(passed_transfer and carry_clean and stop=='transfer_complete'),stop=stop,seconds=h.time,wall_s=time.perf_counter()-wall,object_xml=str(xml.relative_to(ROOT)),mass_kg=mass,friction=.9,hand_friction=a.hand_friction,particles=h.model.particle_count,lift_gate_started_s=lift_start,max_unsupported_hold_s=best,max_lift_mm=max(r['lift_mm'] for r in rows),max_lateral_mm=max(r['lateral_mm'] for r in rows),max_thumb_N=max(r['thumb_N'] for r in rows),max_index_N=max(r['index_N'] for r in rows),max_self_contact_N=max(r['self_contact_peak_N'] for r in rows),max_target_overlap_mm=max(r['max_target_overlap_mm'] for r in rows),grip_target_each_finger_N=a.grip_target,grip_gate_each_finger_N=gate_force,grip_gate_duration_s=.2,force_limits_Nm={'thumb':.2,'index':.1},plan=plan['chosen'],contact_policy='stone COM surface patches; lifted reference until wrist freezes; continuous frozen finger targets at wrist stop; force and slip-based horizontal tightening only' if a.stationary_hold else 'two fixed stone-body surface patches; anatomical palmar pad region; simulator stone pose before lift, frozen lifted reference after gate')
np.savez_compressed(OUT/(tag+'.npz'),time=[r['time_s'] for r in rows],body_q=bframes,joint_q=qframes,target=targets,body_names=h.model.body_label,phase=[r['phase'] for r in rows])
with (OUT/(tag+'.csv')).open('w') as file:w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/(tag+'_contacts.json')).write_text(json.dumps(contacts));(OUT/(tag+'_result.json')).write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(report),flush=True)

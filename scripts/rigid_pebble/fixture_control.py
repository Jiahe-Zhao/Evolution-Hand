"""Fixed flat jaws, same stone; vertical guide versus free 6-DOF, no floor."""
from common import *
from antipodal_plan import PinchPlanner
from scipy.spatial import ConvexHull
import argparse,csv
FIX=OUT/'fixture_control';FIX.mkdir(exist_ok=True)
@wp.kernel
def contact_window(count:wp.array(dtype=int),s0:wp.array(dtype=int),s1:wp.array(dtype=int),force:wp.array(dtype=wp.spatial_vector),normal:wp.array(dtype=wp.vec3),stone:int,left:int,right:int,dt:float,impulse:wp.array(dtype=wp.vec3),load:wp.array(dtype=float)):
 i=wp.tid()
 if i<count[0]:
  other=int(-1);f=wp.spatial_top(force[i])
  if s0[i]==stone:other=s1[i]
  elif s1[i]==stone:other=s0[i];f=-f
  group=int(-1)
  if other==left:group=0
  elif other==right:group=1
  if group>=0:
   wp.atomic_add(impulse,group,f*dt);wp.atomic_add(load,group,wp.abs(wp.dot(f,normal[i]))*dt)
def extract():
 path=ASSETS/'fixture_stone.npz'
 if path.exists():return dict(np.load(path))
 h,_,_=build('left');q=remap_q(h,np.load(ASSETS/'recorded_rigid_motion.npz')['initial_q']);initialize(h,q);p=PinchPlanner(h,q)
 com=p.d.xipos[p.stone_body];angle=np.deg2rad(115.);basis=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
 vertices=(p.geom_vertices(p.sg)-com)@basis;rot=p.d.xmat[p.stone_body].reshape(3,3);tensor=basis.T@rot@h.model.body_inertia.numpy()[h.item]@rot.T@basis
 shape=next(i for i,n in enumerate(h.model.shape_label) if str(n).rsplit('/',1)[-1]=='stone0')
 data=dict(vertices=vertices,faces=ConvexHull(vertices).simplices,inertia=tensor,mass=float(h.model.body_mass.numpy()[h.item]),stone_ke=float(h.model.shape_material_ke.numpy()[shape]),stone_kd=float(h.model.shape_material_kd.numpy()[shape]),source_com_world=com,source_basis=basis)
 np.savez_compressed(path,**data);return data
class Fixture:
 def __init__(self,data,mode,profile,indent_mm,dt=.00025,iterations=40,jaws=True,gravity=True):
  self.dt=dt;self.mode=mode;self.profile=profile;self.indent_mm=indent_mm;self.data=data
  b=newton.ModelBuilder(gravity=(0.,0.,-9.81 if gravity else 0.));newton.solvers.SolverMuJoCo.register_custom_attributes(b)
  start=wp.transform(wp.vec3(0.,0.,.05),wp.quat_identity());body=b.add_link(xform=start,mass=float(data['mass']),com=wp.vec3(0.,0.,0.),inertia=wp.mat33(data['inertia'].astype(np.float32)),label='stone',lock_inertia=True)
  if mode=='guided':j=b.add_joint_prismatic(-1,body,parent_xform=start,axis=newton.Axis.Z,target_ke=0.,target_kd=0.,damping=0.,friction=0.,armature=0.,label='vertical_free')
  else:j=b.add_joint_free(body,parent_xform=start,label='stone_free')
  b.add_articulation([j]);mesh=newton.Mesh(vertices=data['vertices'].astype(np.float32),indices=data['faces'].astype(np.int32).ravel())
  self.stone=b.add_shape_mesh(body,mesh=mesh,cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=.9,ke=float(data['stone_ke']),kd=float(data['stone_kd'])),label='stone_surface')
  self.jaw_shapes=[];bounds=[data['vertices'][:,0].min()+indent_mm/1000,data['vertices'][:,0].max()-indent_mm/1000]
  if jaws:
   for k,inner in enumerate(bounds):
    x=inner+(-.005 if k==0 else .005)
    self.jaw_shapes.append(b.add_shape_box(-1,xform=wp.transform(wp.vec3(float(x),0.,.05),wp.quat_identity()),hx=.005,hy=.03,hz=.03,cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=.9,ke=20000.,kd=100.),label='left_jaw' if k==0 else 'right_jaw'))
  b.request_contact_attributes('force');self.model=b.finalize(device='cuda:0');self.state=self.model.state();self.next=self.model.state();newton.eval_fk(self.model,self.model.joint_q,self.model.joint_qd,self.state);self.control=self.model.control()
  cone='pyramidal' if profile=='base' else 'elliptic';imp=1. if profile in ['base','elliptic1'] else 10. if profile=='elliptic10' else 100.
  self.solver=newton.solvers.SolverMuJoCo(self.model,use_mujoco_contacts=True,iterations=iterations,nconmax=128,njmax=512,integrator='implicitfast',cone=cone,impratio=imp)
  self.pipeline=newton.CollisionPipeline(self.model,rigid_contact_max=max(128,self.solver.get_max_contact_count()));self.contacts=self.pipeline.contacts()
  self.impulse=wp.zeros(2,dtype=wp.vec3);self.load=wp.zeros(2);self.graph=None;self.elapsed=0.;self.start=self.state.body_q.numpy()[body].copy();self.body=body
 def step(self):
  self.state.clear_forces();self.control.joint_f.zero_();self.solver.step(self.state,self.next,self.control,None,self.dt);self.state,self.next=self.next,self.state;self.solver.update_contacts(self.contacts,self.state)
  c=self.contacts
  if self.jaw_shapes:wp.launch(contact_window,c.rigid_contact_max,inputs=[c.rigid_contact_count,c.rigid_contact_shape0,c.rigid_contact_shape1,c.force,c.rigid_contact_normal,self.stone,*self.jaw_shapes,self.dt,self.impulse,self.load])
 def advance(self):
  count=round(.01/self.dt);self.impulse.zero_();self.load.zero_()
  if self.graph is None:
   self.step();self.step();count-=2
   with wp.ScopedCapture(device='cuda:0') as capture:self.step();self.step()
   self.graph=capture.graph
  for _ in range(count//2):wp.capture_launch(self.graph)
  self.elapsed+=.01
 def run(self,seconds,tag=None):
  rows=[];poses=[];stop='duration';peak=0.;norm_mu=[]
  for _ in range(round(seconds/.01)):
   self.advance();pose=self.state.body_q.numpy()[self.body];forces=self.impulse.numpy()/.01;normal=self.load.numpy()/.01;n=int(self.contacts.rigid_contact_count.numpy()[0]);dist=self.solver.mjw_data.contact.dist.numpy().ravel()[:n];depth=float(max(0.,-dist.min())*1000) if n else 0.;peak=max(peak,depth)
   angle=float(np.rad2deg((R.from_quat(self.start[3:]).inv()*R.from_quat(pose[3:])).magnitude()));drop=float((self.start[2]-pose[2])*1000)
   rows.append(dict(time_s=self.elapsed,left_N=float(normal[0]),right_N=float(normal[1]),up_N=float(forces[:,2].sum()),drop_mm=drop,rotation_deg=angle,overlap_mm=depth,finite=bool(np.isfinite(pose).all())))
   poses.append(pose)
   if not rows[-1]['finite']:stop='nonfinite';break
   if depth>.8:stop='penetration_limit';break
   if abs(drop)>20 and self.jaw_shapes:stop='slid_20mm';break
  tail=rows[-min(10,len(rows)):];n=int(self.contacts.rigid_contact_count.numpy()[0]);mu=self.solver.mjw_data.contact.friction.numpy().reshape(-1,5)[:n,0].tolist()
  result=dict(mode=self.mode,profile=self.profile,indent_mm=self.indent_mm,dt=self.dt,iterations=self.solver.mj_model.opt.iterations,mu=.9,live_contact_mu=sorted(set(mu)),mass_kg=float(self.model.body_mass.numpy()[self.body]),stone_ke=float(self.data['stone_ke']),stone_kd=float(self.data['stone_kd']),cone=int(self.solver.mj_model.opt.cone),impratio=float(self.solver.mj_model.opt.impratio),stop=stop,seconds=self.elapsed,final_drop_mm=rows[-1]['drop_mm'],max_drop_mm=max(r['drop_mm'] for r in rows),max_rotation_deg=max(r['rotation_deg'] for r in rows),max_overlap_mm=peak,tail_left_N=float(np.mean([r['left_N'] for r in tail])),tail_right_N=float(np.mean([r['right_N'] for r in tail])),tail_up_N=float(np.mean([r['up_N'] for r in tail])),final=rows[-1],jaw_inner_x_m=[float(self.data['vertices'][:,0].min()+self.indent_mm/1000),float(self.data['vertices'][:,0].max()-self.indent_mm/1000)])
  if tag:
   (FIX/(tag+'.json')).write_text(json.dumps(result,indent=2)+'\n')
   with (FIX/(tag+'.csv')).open('w') as file:w=csv.DictWriter(file,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
   np.savez_compressed(FIX/(tag+'.npz'),body_q=poses,time=[r['time_s'] for r in rows])
  return result
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--profile',default='elliptic10');ap.add_argument('--mode',default='guided');ap.add_argument('--indent-mm',type=float,default=.3);ap.add_argument('--seconds',type=float,default=10.);ap.add_argument('--dt',type=float,default=.00025);ap.add_argument('--iterations',type=int,default=40);ap.add_argument('--no-jaws',action='store_true');ap.add_argument('--no-gravity',action='store_true');ap.add_argument('--tag',default='probe');a=ap.parse_args()
 result=Fixture(extract(),a.mode,a.profile,a.indent_mm,a.dt,a.iterations,not a.no_jaws,not a.no_gravity).run(a.seconds,a.tag);print('FIXTURE',json.dumps(result),flush=True)

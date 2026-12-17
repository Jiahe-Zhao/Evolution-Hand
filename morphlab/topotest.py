from morphlab.p0 import *
from morphlab.variable import *
from collections import Counter
def run(n):
 path=root/f'T{n}.xml';meta=json.loads(path.with_suffix('.json').read_text())
 b=newton.ModelBuilder(gravity=-9.81);newton.solvers.SolverMuJoCo.register_custom_attributes(b)
 b.add_mjcf(str(path),collapse_fixed_joints=False,enable_self_collisions=True)
 ref=mj.MjModel.from_xml_path(str(path))
 for j,label in enumerate(b.joint_label):
  if b.joint_type[j]!=newton.JointType.FIXED:
   b.joint_effort_limit[b.joint_qd_start[j]]=float(ref.actuator(str(label).split('/')[-1]).forcerange[1])
 m=b.finalize(device='cuda:0');s=m.state();t=m.state();newton.eval_fk(m,m.joint_q,m.joint_qd,s);ctrl=m.control()
 solver=newton.solvers.SolverMuJoCo(m,solver='newton',integrator='implicitfast',iterations=20,use_mujoco_cpu=False)
 names=[str(x).split('/')[-1] for i,x in enumerate(m.joint_label) if m.joint_type.numpy()[i]!=newton.JointType.FIXED]
 print('config',names,m.joint_target_ke.numpy(),m.joint_effort_limit.numpy(),flush=True)
 cmd=[.4 if 'flex' in j else -.4 if 'sweep' in j else 0 for j in meta['actions']]
 a=targets(meta,cmd);goal=np.array([a[j] for j in names],np.float32)
 track=[];pen=0
 for i in range(800):
  command=goal*min(1,i/200)
  if n==6 and i>=500:
   command=command.copy();command[-2:]=.4*max(0,1-(i-500)/200)
  ctrl.joint_target_q.assign(command);solver.step(s,t,ctrl,None,.001);s,t=t,s
  if i%10==9:
   track.append(s.joint_q.numpy().copy());d=solver.mjw_data;nc=int(d.nacon.numpy()[0]);pen=max(pen,-1000*d.contact.dist.numpy()[:nc].min(initial=0))
 print(n,'test',np.round(track[-1],3),pen,flush=True)
 np.save(root/f'T{n}trace.npy',track)
for n in [4,5,6]:run(n)

from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ax50_rigid.scenes import create
import numpy as np,warp as wp,newton,mujoco
from scipy.spatial.transform import Rotation as R
ASSETS=ROOT/'assets/rigid_pebble_1130';OUT=ROOT/'outputs/rigid_pebble_1130';OUT.mkdir(parents=True,exist_ok=True)
S=np.diag([1.,-1.,1.]);A=np.diag([1.,1.,-1.]);SHIFT=np.array([0.,.006,0.])
def mirror_xml(source=None):
 import xml.etree.ElementTree as E
 source=Path(source) if source is not None else ASSETS/'object_50g.xml'
 path=source.with_name(source.stem+'_right.xml')
 tree=E.parse(source);root=tree.getroot()
 for mesh in root.findall('.//mesh'):
  if mesh.get('vertex'):
   v=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3)@S
   mesh.set('vertex',' '.join(map(str,v.ravel())))
  if mesh.get('face'):
   f=np.fromstring(mesh.get('face'),sep=' ',dtype=int).reshape(-1,3)[:,[0,2,1]]
   mesh.set('face',' '.join(map(str,f.ravel())))
 world=root.find('worldbody')
 def walk(parent,isworld=False):
  for node in parent:
   if node.tag not in ['body','geom','inertial','joint','site','freejoint']:continue
   if node.tag in ['body','geom','inertial','site']:
    pos=np.fromstring(node.get('pos','0 0 0'),sep=' ')@S
    if isworld:pos+=SHIFT
    node.set('pos',' '.join(map(str,pos)))
    if node.get('quat'):q=np.fromstring(node.get('quat'),sep=' ');rot=R.from_quat(q[[1,2,3,0]]).as_matrix()
    elif node.get('euler'):rot=R.from_euler('xyz',np.fromstring(node.get('euler'),sep=' ')).as_matrix();del node.attrib['euler']
    else:rot=np.eye(3)
    q=R.from_matrix(S@rot@S).as_quat()[[3,0,1,2]];node.set('quat',' '.join(map(str,q)))
   if node.tag=='body':walk(node)
 walk(world,True);tree.write(path,encoding='utf-8',xml_declaration=True)
 return path

def build(side,object_xml=None):
 c=json.loads((ASSETS/'candidate.json').read_text());position=np.array(c['position'])+[0,0,.05];rotation=R.from_quat(c['orientation']).as_matrix()
 xml=Path(object_xml) if object_xml is not None else ASSETS/'object_50g.xml'
 if side=='right':position=S@position+SHIFT;rotation=S@rotation@A;xml=mirror_xml(xml)
 h=create('ax50-07',side=side,wrist='six_axis',position=position,orientation=R.from_matrix(rotation).as_quat(),gravity=(0,0,-9.81),object_xml=xml)
 # Same contact friction used in the preceding 50 g trial, for both participants.
 h.model.shape_material_mu.assign(np.full(h.model.shape_count,.9,np.float32))
 h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
 return h,c,xml

def remap_q(h,q):
 out=np.array(q,copy=True)
 if h.side=='right':
  for i,n in enumerate(h.joint_names):out[i]*=h.convention.get(n,1.)
  for row in h.free_joint_rows:
   j=row['q_start'];out[j:j+3]=S@out[j:j+3]+SHIFT
   out[j+3:j+7]=R.from_matrix(S@R.from_quat(out[j+3:j+7]).as_matrix()@S).as_quat()
 return out

def initialize(h,q):
 h.reset();h.state.joint_q.assign(q);h.state.joint_qd.zero_()
 newton.eval_fk(h.model,h.state.joint_q,h.state.joint_qd,h.state)
 for name,val in vars(h.state).items():
  dest=getattr(h.next,name,None)
  if isinstance(val,wp.array) and isinstance(dest,wp.array):wp.copy(dest,val)
 h.target.assign(q)
 h._advance_graph=None

def native_fk(h,q):
 m=h.rigid.mj_model;d=mujoco.MjData(m)
 for j,label in enumerate(h.model.joint_label):
  short=str(label).rsplit('/',1)[-1]
  candidates=[i for i in range(m.njnt) if m.joint(i).name.endswith('_Joints_'+short) or m.joint(i).name.endswith('_'+short)]
  if not candidates:continue
  mid=candidates[0];n=7 if m.jnt_type[mid]==mujoco.mjtJoint.mjJNT_FREE else 1
  start=int(h.model.joint_q_start.numpy()[j]);v=q[start:start+n].copy()
  if n==7:v=v[[0,1,2,6,3,4,5]]
  d.qpos[m.jnt_qposadr[mid]:m.jnt_qposadr[mid]+n]=v
 mujoco.mj_forward(m,d)
 return m,d

@wp.kernel
def collect(count:wp.array(dtype=int),s0:wp.array(dtype=int),s1:wp.array(dtype=int),
            sb:wp.array(dtype=int),force:wp.array(dtype=wp.spatial_vector),normal:wp.array(dtype=wp.vec3),
            item:int,thumb:int,index:int,nhand:int,dt:float,total:wp.array(dtype=wp.vec3),loads:wp.array(dtype=float)):
 i=wp.tid()
 if i<count[0]:
  a=sb[s0[i]];b=sb[s1[i]]
  if a==item or b==item:
   other=b;f=wp.spatial_top(force[i])
   if b==item:other=a;f=-f
   group=int(3)
   if other==thumb:group=0
   elif other==index:group=1
   elif other>=0 and other<nhand:group=2
   wp.atomic_add(total,group,f*dt);wp.atomic_add(loads,group,wp.abs(wp.dot(f,normal[i]))*dt)

def instrument(h):
 h.stone_impulse=wp.zeros(4,dtype=wp.vec3);h.stone_normal_impulse=wp.zeros(4)
 h.thumb=h.body_names.index('link_1_2');h.index=h.body_names.index('link_2_3')
 step=h.step
 def record_step(dt=.00025):
  step(dt);c=h.contacts
  wp.launch(collect,c.rigid_contact_max,inputs=[c.rigid_contact_count,c.rigid_contact_shape0,c.rigid_contact_shape1,h.model.shape_body,c.force,c.rigid_contact_normal,h.item,h.thumb,h.index,h.hand_body_count,dt,h.stone_impulse,h.stone_normal_impulse])
 h.step=record_step;h._advance_graph=None

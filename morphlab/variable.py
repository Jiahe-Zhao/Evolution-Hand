from pathlib import Path
import numpy as np,mujoco as mj,json,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
from morphlab.topology import design,opposition_pairs
root=Path('results/p1topo')
def put(parent,tag,**kw):
 def fmt(x):return x if isinstance(x,str) else ' '.join(map(str,np.ravel(x)))
 return ET.SubElement(parent,tag,{k:fmt(v) for k,v in kw.items()})
def rot(x):return R.from_quat(np.roll(x,-1)).as_matrix()
def quat(x):return np.roll(R.from_matrix(x).as_quat(),1)
def generate(n,src='results/gen8/H00/scene.mjb',folder=root):
 folder.mkdir(parents=True,exist_ok=True)
 m=mj.MjModel.from_binary_path(str(src));xml=ET.Element('mujoco',model=f'T{n}')
 put(xml,'compiler',angle='radian',inertiafromgeom='false',fusestatic='false')
 put(xml,'option',gravity=[0,0,-9.81],timestep=.001,iterations=20,integrator='implicitfast')
 assets=put(xml,'asset');world=put(xml,'worldbody');palm=put(world,'body',name='palm');contact=put(xml,'contact');act=put(xml,'actuator')
 nodes={8:palm};geoms={};js=[];deps={}
 I=np.eye(3);F=np.diag([-1,1,1]);S=np.diag([1,1,-1])
 for i in list(range(9,34))+([129,130,131,132,133] if n==6 else []):
  if n==4 and 24<=i<=28:continue
  b=i%100;mir=i>100;parent=int(m.body_parentid[b]);p=parent+100 if mir and parent!=8 else parent
  A=F if mir else I;P=S if mir and parent==8 else A
  name=('ulnar_' if mir else '')+m.body(b).name.split('Geometry_')[-1]
  node=nodes[i]=put(nodes[p],'body',name=name,pos=P@m.body_pos[b],quat=quat(P@rot(m.body_quat[b])@A))
  put(node,'inertial',mass=m.body_mass[b],pos=A@m.body_ipos[b],quat=quat(A@rot(m.body_iquat[b])@A),diaginertia=m.body_inertia[b])
  j=int(m.body_jntadr[b]);jn=('ulnar_' if mir else '')+m.joint(j).name.split('Joints_')[-1]
  put(node,'joint',name=jn,type='hinge',pos=A@m.jnt_pos[j],axis=np.linalg.det(A)*A@m.jnt_axis[j],range=m.jnt_range[j],limited='true',damping=m.dof_damping[j],armature=m.dof_armature[j])
  put(act,'position',name=jn,joint=jn,kp=m.actuator_gainprm[j,0],kv=-m.actuator_biasprm[j,2],forcerange=m.jnt_actfrcrange[j],forcelimited='true')
  if jn.endswith('flex_3'):deps[jn]=jn[:-1]+'2'
  else:js.append(jn)
  if not m.body_geomnum[b]:continue
  g=int(m.body_geomadr[b]);geoms[i]=g;l=m.geom_dataid[g];u=m.mesh_vertadr[l]
  v=(m.mesh_vert[u:u+m.mesh_vertnum[l]]@rot(m.geom_quat[g]).T+m.geom_pos[g])@A
  put(assets,'mesh',name=name,vertex=v)
  put(node,'geom',name=name,type='mesh',mesh=name,friction=m.geom_friction[g],solref=m.geom_solref[g],solimp=m.geom_solimp[g],gap=.0008)
 def equivalent(i):return (i-15 if 24<=i<=28 else i-5 if 19<=i<=23 else i)%100
 for i,g in geoms.items():
  for l,h in geoms.items():
   if i>=l:continue
   if l>=100 and 29<=i<=33:continue
   a,b=sorted([equivalent(i) if l>=100 else i,l%100])
   ga,gb=m.body_geomadr[[a,b]]
   if ((a<<16)+b in m.exclude_signature or not (m.geom_contype[ga]&m.geom_conaffinity[gb] or m.geom_contype[gb]&m.geom_conaffinity[ga])):
    put(contact,'exclude',body1=nodes[i].get('name'),body2=nodes[l].get('name'))
 path=folder/f'T{n}.xml';ET.ElementTree(xml).write(path)
 model=mj.MjModel.from_xml_path(str(path));mj.mj_saveModel(model,str(path.with_suffix('.mjb')))
 meta=dict(actions=js,dependent=deps,tactile=[nodes[i].get('name') for i in geoms],pairs=opposition_pairs(design(n)))
 path.with_suffix('.json').write_text(json.dumps(meta,indent=2));return model,meta
def targets(meta,cmd):
 t=dict(zip(meta['actions'],cmd,strict=True))
 for j,p in meta['dependent'].items():t[j]=.65*t[p]
 return t
def sense(m,d,meta):
 f={k:np.zeros(3) for k in meta['tactile']};w=np.empty(6)
 for i,c in enumerate(d.contact):
  mj.mj_contactForce(m,d,i,w)
  for g,s in zip(c.geom,[-1,1]):
   key=m.body(m.geom_bodyid[g]).name
   if key in f:f[key]+=s*(w[:3]@c.frame.reshape(3,3))
 return np.array(list(f.values()))
if __name__=='__main__':
 for n in (4,5,6):
  m,h=generate(n);d=mj.MjData(m);mj.mj_forward(m,d)
  print(n,m.nq,len(h['actions']),len(h['tactile']),[(m.geom(c.geom[0]).name,m.geom(c.geom[1]).name,c.dist) for c in d.contact if c.dist<0][:6])

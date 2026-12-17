import csv,sys,copy,hashlib,json
from pathlib import Path
from functools import lru_cache
from multiprocessing import Pool
import numpy as np,mujoco as mj,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull
from morphlab.variable import put
out=Path('results/p26');out.mkdir(exist_ok=True)
shapes=['sphere','cylinder','box','rock']
paths={4:'p1topo/T4',5:'p1topo/T5',6:'rest6/x5z44s-0.5h0.2t0.6'}
def write(n,rows):
 with open(out/(n+'.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@lru_cache(None)
def xml(t):return ET.parse('results/'+paths[t]+'.xml').getroot()
def scene(t,o,res):
 x=copy.deepcopy(xml(t));x.find('compiler').set('inertiafromgeom','auto')
 b=put(x.find('worldbody'),'body',name='obj',simple='false',pos=[0,.2,0]);put(b,'freejoint')
 h=o['shape'];r=o['D']/2000;kw=dict(type=h,size=[r])
 if h=='cylinder':kw['size']=[r,r*1.9]
 if h=='box':kw['size']=[r*.85,r,r*1.35]
 if h=='rock':
  rng=np.random.default_rng(o['stone']);v=rng.normal(size=(62,3));v/=np.linalg.norm(v,axis=1)[:,None];v*=rng.uniform(.8,1.12,(62,1))*[1,.9,1.22]*r
  put(x.find('asset'),'mesh',name='stone',vertex=v.ravel());kw=dict(type='mesh',mesh='stone')
 put(b,'geom',name='obj',mass=o['mass']/1000,friction=[o['mu'],.005,.0001],solref=[.004,1],priority=2,**kw)
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));d=mj.MjData(m)
 assert m.geom_bodyid[-1]==m.nbody-1 and m.nu==5*t and (m.actuator_trnid[:,0]==np.arange(m.nu)).all()
 m.body_ipos[-1]+=np.array(o['com'])/1000
 if res=='equal':
  k=.035947168405982666/m.body_mass[:-1].sum()
  m.body_mass[:-1]*=k;m.body_inertia[:-1]*=k
  m.actuator_forcerange[:]*=17.2/m.actuator_forcerange[:,1].sum()
 mj.mj_setConst(m,d)
 return m,d
def sample(h,seed,i):
 rng=np.random.default_rng([seed,i,shapes.index(h)])
 x,z=rng.uniform(-15,15,2);height=rng.uniform(-5,5);tilt=rng.uniform(-30,30);yaw=rng.uniform(0,180)
 if h=='sphere':tilt=yaw=0
 rot=R.from_euler('yx',[yaw,tilt],degrees=True)
 com=rng.normal(size=3);com=com/np.linalg.norm(com)*5*rng.random()**(1/3)
 return dict(shape=h,seed=seed,i=i,x=x,z=z,height=height,tilt=tilt,yaw=yaw,quat=np.roll(rot.as_quat(),1).tolist(),com=com.tolist(),mu=rng.uniform(.4,1),mass=rng.uniform(20,150),D=rng.uniform(40,60),stone=int(rng.integers(1,10000000)))
def nominal(h):
 o=sample(h,0,0);o.update(x=0,z=0,height=0,tilt=0,yaw=0,quat=[1,0,0,0],com=[0]*3,mu=.8,mass=85,D=50,stone=700)
 if o["seed"]==0 and o["shape"]=="cylinder":o.update(yaw=45,quat=np.roll(R.from_euler("y",45,degrees=True).as_quat(),1).tolist())
 return o
def position(o):
 m,d=scene(5,o,'native');d.qpos[-7:]=[(51+o['x'])*.001,.135,(14+o['z'])*.001,*o['quat']]
 for _ in range(12):
  mj.mj_fwdPosition(m,d);gap=min(mj.mj_geomDistance(m,d,i,19,.25,None) for i in [0,4,8,12])
  if abs(gap-.0002)<.000001:break
  d.qpos[-6]-=gap-.0002
 d.qpos[-6]+=(5+o['height'])*.001
 o['pos']=d.qpos[-7:].tolist()
 return o
def roles(m,t):
 count=min(t-1,4);groups=[];segment=[];tips=[[] for _ in range(t-count)]
 for g in range(m.ngeom-1):
  n=m.geom(g).name
  if n.startswith('skin'):a,b=-1,0
  elif n.startswith('ulnar'):a,b=5,5
  elif n.startswith('link_1_'):a,b=count,5
  else:
   a,b=map(int,n.split('_')[1:]);a=a-2 if b else t;b=[1,3,5,5][b]
  if count<=a<t and n!='ulnar_thenar':tips[a-count].append(g)
  groups.append(a);segment.append(b)
 return count,groups,segment,tips
def plan(m,d,t,o):
 n,gp,seg,tips=roles(m,t);q=d.qpos;obj=m.ngeom-1
 q[-7:]=o['pos'];q[:-7]=0
 rng=np.random.default_rng(146)
 lo,hi=m.jnt_range[n*5:m.nu].T;configs=rng.uniform(lo,hi,(600,len(lo)))
 if t==6:
  configs[:200,5:]=0;configs[200:300,:5]=0
 configs[-1]=0
 best=1e9;pick=None
 for cand in configs:
  q[n*5:m.nu]=cand;mj.mj_fwdPosition(m,d)
  if any(cc.dist<0 for cc in d.contact):continue
  loss=0.
  for gs in tips:
   gap=min(mj.mj_geomDistance(m,d,j,obj,.25,None) for j in gs)
   if gap<.00015:loss=1e9;break
   P=d.geom_xpos[gs[-1]]-q[-7:-4]
   loss+=abs(gap-.0015)+.19*abs(P[1]-.00036*o['D'])+.14*abs(P[2])+.1*abs(P[0])
  if loss<best:best=loss;pick=cand.copy()
 if pick is None:return None
 q[n*5:m.nu]=pick;mj.mj_forward(m,d)
 goal=q[:m.nu].copy();J=np.zeros((3,m.nv));dist=np.zeros(6)
 for j,gs in enumerate(tips):
  g=min(gs,key=lambda g:mj.mj_geomDistance(m,d,g,obj,.25,None));mj.mj_geomDistance(m,d,g,obj,.25,dist)
  mj.mj_jac(m,d,J,None,dist[:3],m.geom_bodyid[g]);sl=slice((n+j)*5,(n+j+1)*5)
  v=J[:,sl].T@(dist[3:]-dist[:3]);goal[sl]+=v/max(np.linalg.norm(v),1e-10)*.35
 for j in range(n):goal[j*5:j*5+5]=[.045,(j-1.5)*.105-.04,1.45,1.25,.8125] if o['shape'] in ('sphere','rock') else [.045,(1.5-j)*.05,1.38,1.48,.962]
 return q[:m.nu].copy(),np.clip(goal,*m.jnt_range[:m.nu].T)
@lru_cache(None)
def fixed(t,h):
 o=position(nominal(h));return plan(*scene(t,o,'native'),t,o)
if __name__=='__main__':
 for t in [4,5,6]:
  for h in shapes:print(t,h,fixed(t,h) is not None,position(nominal(h))['pos'][:3])

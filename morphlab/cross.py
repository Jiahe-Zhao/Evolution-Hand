from morphlab.crossik import names,out,Pool
from morphlab import pinch as P,forcep2 as F,indep as I,dex as D,pre2 as E,inhand as H,trial as T,cycle as C
import numpy as np,mujoco as mj,csv,copy,inspect,sys
from functools import lru_cache
from morphlab.wrap import ET,put
policies=['25','27c','27a','29c','29a']
@lru_cache(None)
def build(n,case,kind):
 x=ET.parse(f'results/wrap/{n}/T5.xml').getroot();act=x.find('actuator')
 for i in ([2,5] if case=='27' else [2,3,4,5] if case=='29' else []):
  body=x.find(f".//body[@name='link_{i}_0']");j=body.find('joint');h=copy.deepcopy(j);name=f'lat{i}'
  h.attrib.update(name=name,axis='0 1 0',range='-0.174532925 0.174532925');body.insert(list(body).index(j),h)
  a=act.find(f"position[@joint='arch_{i}']");a.set('forcerange','-0.5 0.5');e=copy.deepcopy(a);e.attrib.update(name=name,joint=name);act.append(e)
 if kind:
  x.find('compiler').set('inertiafromgeom','auto');b=put(x.find('worldbody'),'body',name='obj',pos=[0,0,0])
  if kind==1:
   put(b,'joint',type='slide',axis=[0,1,0]);put(b,'geom',mass=.15,type='box',size=[.021,.003,.009],friction=[.8,.005,.0001],solref=[.024,1])
  else:
   put(b,'freejoint');put(b,'geom',mass=.05,type='sphere',size=[kind/2000,.065],friction=[.8,.005,.0001],solref=[.004,1])
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'))
 if kind>1:
  m.geom_condim[19]=4;m.body_mass[-1]=.012;m.body_inertia[-1]=.4*.012*(kind/2000)**2;mj.mj_setConst(m,mj.MjData(m))
 return m
class Bridge:
 def __init__(self,m):
  kind=0 if m.nq==25 else 1 if m.nq==26 else round(m.geom_size[19,0]*2000)
  self.M=M=build(hand,policy[:2],kind)
  if kind==1:M=copy.copy(M);self.M=M;M.body_pos[-1]=m.body_pos[-1]
  assert np.array_equal(m.body_mass,M.body_mass) and np.array_equal(m.exclude_signature,M.exclude_signature)
  assert m.actuator_forcerange[:,1].sum()==M.actuator_forcerange[:,1].sum()
  self.d=mj.MjData(M);self.i=M.actuator_trnid[:25,0];self.j=M.actuator_trnid[25:,0]
  self.u=np.r_[self.i,np.arange(M.nu,M.nq)];self.v=np.r_[self.i,np.arange(M.nu,M.nv)]
  self.qpos=m.qpos0.copy();self.qvel=np.zeros(m.nv);self.ctrl=np.zeros(25);self.a=np.zeros(len(self.j))
 def __getattr__(self,k):return getattr(self.d,k)
 def __copy__(self):
  b=object.__new__(Bridge);b.__dict__=self.__dict__.copy()
  for i in ['d','qpos','qvel','ctrl','a']:setattr(b,i,copy.copy(getattr(self,i)))
  return b
 def sync(self):
  d=self.d;d.qpos[self.u]=self.qpos;d.qvel[self.v]=self.qvel;d.ctrl[:25]=self.ctrl
class Adapter:
 def __getattr__(self,k):return getattr(mj,k)
 def mj_step(self,m,b):
  b.sync();d=b.d
  if policy.endswith('a'):
   b.a+=.12*(-d.qfrc_constraint[b.j]-b.a)
   d.ctrl[25:]=np.clip(.75*b.a,-.06,.06)/4
  mj.mj_step(b.M,d);b.qpos[:]=d.qpos[b.u];b.qvel[:]=d.qvel[b.v]
 def mj_forward(self,m,b):
  if not isinstance(b,Bridge):return mj.mj_forward(m,b)
  b.sync();mj.mj_forward(b.M,b.d)
 def mj_contactForce(self,m,b,j,w):
  mj.mj_contactForce(b.M,b.d,j,w)
 def mj_geomDistance(self,m,b,*args):
  return mj.mj_geomDistance(b.M,b.d,*args) if isinstance(b,Bridge) else mj.mj_geomDistance(m,b,*args)
 def mj_jac(self,m,b,J,R,p,i):
  if not isinstance(b,Bridge):return mj.mj_jac(m,b,J,R,p,i)
  K=np.empty((3,b.M.nv));mj.mj_jac(b.M,b.d,K,R,p,i);J[:]=K[:,b.v]
adapter=Adapter()
def patch(func,mod):
 s=inspect.getsource(func).replace('mj.MjData(m)','Bridge(m)')
 mod.Bridge=Bridge;exec(s,vars(mod))
for mod in [I,P,F,H,E,D,C,T]:mod.mj=adapter;mod.hands=[];mod.pilot=[]
for mod,fn in [(P,P.run),(I,I.simulate),(F,F.sim),(H,H.start),(E,E.prep)]:patch(fn,mod)
D.start=H.start;D.prep=E.prep
exec(inspect.getsource(P.plan).replace('.0011 if mode','.0008 if mode'),vars(P))
def opp(i):
 m=build(hand,policy[:2],0);rows=[];gs=[18,3+4*i];ids=m.geom_bodyid[gs];b=mj.MjData(m);mj.mj_forward(m,b);size=[]
 for g,h in zip(gs,ids):
  l=m.geom_dataid[g];u=m.mesh_vertadr[l];v=(m.mesh_vert[u:u+m.mesh_vertnum[l]]@b.geom_xmat[g].reshape(3,3).T+b.geom_xpos[g]-b.xpos[h])@b.xmat[h].reshape(3,3);size.append(v.max(0))
 for k,q in enumerate(np.load(out/f'{hand}_{i}r.npy')[:,7:32]):
  for delay in [0,.22,-.22]:
   d=Bridge(build(hand,'25',0));peak=0;lo=1e9
   for s in range(650):
    t=min(1,s/450);d.ctrl[:]=q*((3-2*t)*t*t)
    if delay:
     u=min(1,max(0,(s/450-abs(delay))/(1-abs(delay))));sl=slice(20,25) if delay>0 else slice(0,20);d.ctrl[sl]=q[sl]*(3-2*u)*u*u
    adapter.mj_step(None,d);p=0.
    for j,c in enumerate(d.contact):
     peak=max(peak,-c.dist*1000)
     if s<550 or c.dist>0 or set(c.geom)!=set(gs):continue
     w=np.zeros(6);adapter.mj_contactForce(None,d,j,w);r=d.xmat[ids].reshape(2,3,3)
     uv=np.einsum('bi,bij->bj',c.pos-d.xpos[ids],r)/size
     dot=(r[:,:,1]@c.frame[:3])*np.where(c.geom[0]==gs,[1.],[-1.])
     if (uv[:,1]>.3).all() and (uv[:,2]>.2).all() and (abs(uv[:,0])<.8).all() and min(dot)>.3:p+=w[0]
    if s>=550:lo=min(lo,p)
   rows.append(dict(name=hand,task=i,trial=k,delay=delay,peak=peak,force=lo,passed=int(lo>.01 and peak<=.8)))
 return rows
def job(arg):
 global hand,policy
 hand,policy,task,j=arg
 if task=='opp':r=opp(j)
 elif task=='ind':r=[I.case((hand,j))[1]]
 elif task=='force':r=[F.job((hand,j))[1]]
 elif task=='pinch':
  r=[dict(zip('name mode trial passed reason peak slip extra valid_ms minN'.split(),P.run((hand,j,k)))) for k in [*range(12),*range(100,112)]]
 else:r=D.job((hand,*j))
 return [dict(policy=policy,**t) for t in r]
def batch(task,jobs):
 with Pool(21) as pool,open(out/(task+'.csv'),'w') as f:
  w=None
  for rs in pool.imap(job,jobs):
   if not rs:continue
   if not w:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader()
   w.writerows(rs);f.flush()
if __name__=='__main__':
 for task in sys.argv[1:]:
  jobs=[]
  for n in names:
   if task=='dex':
    H.passed=[r for r in H.read(out/'pinch.csv') if r['policy']=='25']
    cases=[a[1:] for a in D.jobs([n])]
   else:cases={'opp':range(4),'pinch':P.modes,'ind':I.jobs,'force':F.tasks}[task]
   jobs.extend((n,x,task,j) for x in policies for j in cases)
  batch(task,jobs)

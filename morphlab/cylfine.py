from morphlab.palmneutral import *
from scipy.optimize import least_squares,linprog
from multiprocessing import Pool
import json,itertools
out=Path('results/cylfine25');out.mkdir(exist_ok=True)
cases=[('LH0020',70,'f13'),('LS10520',50,'f14'),('LS03420',50,'f28')]
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options')
def obj(x,b,h,D):
 kw=dict(name='obj',mass=.05,friction=[.8,.005,.0001],solref=[.004,1])
 if h=='rock':
  rng=np.random.default_rng(127+D);p=rng.normal(size=(54,3));p/=np.linalg.norm(p,axis=1)[:,None];p*=rng.uniform(.82,1.12,(54,1))*[1,.84,1.18]*np.float64(D/2000)
  ET.SubElement(x.find('asset'),'mesh',name='stone',vertex=' '.join(map(str,p.ravel())))
  put(b,'geom',type='mesh',mesh='stone',**kw)
 else:put(b,'geom',type=h,size=[D/2000,.065],**kw)
def scene(n,h,D):
 x=ET.parse(Path('results/wrap')/n/'T5.xml').getroot();x.find('compiler').set('inertiafromgeom','auto')
 b=put(x.find('worldbody'),'body',name='obj',pos=[0,.2,0]);put(b,'freejoint');obj(x,b,h,D)
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));return m,mj.MjData(m)
def work(task):
 idx,dx,dz,h,D=task;n,_,k=cases[idx];m,d=scene(n,h,D)
 x,z,_=focus[int(k[1:])%12];m.opt.ccd_tolerance=1e-11;m.opt.ccd_iterations=120;pos=place(m,d,D,x+dx,z+dz+20,-32)
 rng=np.random.default_rng(19021+idx)
 lo,hi=m.jnt_range[:25].T
 groups=[[0,4,8,12],[16,17,18]]+[list(range(i,i+3)) for i in (1,5,9,13)]
 def fk(q):
  d.qpos[:25]=q;mj.mj_fwdPosition(m,d)
 def gaps():
  return np.array([1000*mj.mj_geomDistance(m,d,i,19,.2,None) for i in range(19)])
 def fun(q):
  fk(q);g=gaps();selfgap=np.zeros(19)
  for c in d.contact:
   if 19 not in c.geom:
    a=min(c.geom);selfgap[a]=min(selfgap[a],1000*c.dist-.02)
  return np.r_[[(min(g[t])-.0003) for t in targets],np.minimum(g-.0001,0)*3,selfgap*3,.0001*(q-q0)]
 def check(q):
  fk(q);g=gaps()
  if min(g)<0 or any(c.dist<0 for c in d.contact):return 'penetration'
  active=np.where(g<.002)[0]
  if not all(set(t)&set(active) for t in targets):return 'gap'
  normals=[];A=[];T=[];cost=[];J=np.zeros((3,m.nv))
  for i in active:
   contacts=[c for c in d.contact if set(c.geom)=={i,19}]
   if not contacts:return 'missing'
   c=min(contacts,key=lambda c:c.dist);u=c.frame[:3].copy()*(1 if c.geom[0]==i else -1);normals.append(u)
   p=c.pos.copy()
   a=np.cross(u,np.eye(3)[np.argmin(abs(u))]);a/=np.linalg.norm(a);b=np.cross(u,a)
   mj.mj_jac(m,d,J,None,p,m.geom_bodyid[i])
   for j,v in enumerate([a,-a,b,-b,np.zeros(3)]):
    cost.append(1+20*(i<16 and i%4==0 and j<4))
    f=u+.55*v;A.append(np.r_[f,np.cross(p-d.xipos[-1],f)*100]);T.append(J[:,:25].T@f)
  angle=max([0]+[np.degrees(np.arccos(np.clip(u@v,-1,1))) for i,u in zip(active,normals) for j,v in zip(active,normals) if i>=16 and j<16 and j%4])
  if angle<100 or not any(i<16 and i%4 in (1,2) for i in active):return 'angle'
  F=np.array(A).T;T=np.array(T).T;E=np.repeat(np.eye(len(active)),5,axis=1)
  P=np.repeat([i<16 and i%4==0 for i in active],5);b=d.qfrc_bias[:25].copy()
  lim=m.actuator_forcerange[:25,1]
  res=linprog(cost,A_eq=F,b_eq=[0,0,.4905,0,0,0],A_ub=np.vstack([-E,E,-F[2]*P,T,-T]),b_ub=np.r_[np.full(len(active),-.051),np.full(len(active),2.5),-.051,lim-b,lim+b],method='highs',options={'threads':1})
  if not res.success:return 'force'
  w=res.x;err=F@w-[0,0,.4905,0,0,0]
  return dict(quat=pos[3:].tolist(),shape=h,D=D,q=q.tolist(),center=pos[:3].tolist(),active=active.tolist(),gap_mm=g[active].tolist(),angle=angle,normal_N=(E@w).tolist(),force_N=(F[:3]*w).reshape(3,-1,5).sum(2).T.tolist(),torque=(T@w+b).tolist(),residual_N=np.linalg.norm(err[:3]),residual_Nm=np.linalg.norm(err[3:])/100,palm_N=float((P*F[2])@w),digits=len(set(i//4 for i in active if i<16 and i%4)))
 bank=[]
 for q in rng.uniform(lo,hi,(480,25)):
  fk(q);g=gaps();bank.append((q,g))
 pools=[]
 for t in groups[1:]:
  pools.append([q for q,g in sorted(bank,key=lambda r:abs(min(r[1][t])))[:45]])
 result=[]
 for j in range(48):
  q0=np.zeros(25)
  for i,pool in zip([4,0,1,2,3],pools):q0[5*i:5*i+5]=pool[rng.integers(45)][5*i:5*i+5]
  targets=groups[:2]+[groups[2+i] for i in rng.choice(4,4-j%3,replace=False)]
  q=least_squares(fun,q0,bounds=(lo,hi),max_nfev=45,diff_step=1e-5,ftol=1e-7).x
  r=check(q)
  result.append(dict(name=n,dx=dx,dz=dz,trial=j,status=r if isinstance(r,str) else 'ok',data={} if isinstance(r,str) else r))
  if sum(v['status']=='ok' for v in result)>=3:break
 (out/f'{h}_{D}_{n}_{dx}_{dz}.json').write_text(json.dumps(result))
 print(task,[v['status'] for v in result].count('ok'),flush=True)

if __name__=='__main__':
 tasks=[(i,x,z,h,D) for h,D in itertools.product(['cylinder'],[40,60]) for i in range(3) for x,z in [(0,0),(-8,0),(8,0),(0,-8),(0,8)]]
 with Pool(22) as pool:pool.map(work,tasks,chunksize=1)

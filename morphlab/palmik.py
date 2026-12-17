from morphlab.wrap import *
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from functools import lru_cache
dest=Path('results/pinch');dest.mkdir(exist_ok=True)
modes=['tip','pad','side','tripod']
@lru_cache(None)
def get(n):
 m,d=model(n,'sphere',30)
 m.geom_condim[19]=4;m.body_mass[-1]=.012;m.body_inertia[-1]=.4*.012*.015**2;mj.mj_setConst(m,d);mj.mj_forward(m,d)
 sizes={}
 for g in [2,3,7,18]:
  l=m.geom_dataid[g];u=m.mesh_vertadr[l];b=m.geom_bodyid[g];r=d.xmat[b].reshape(3,3)
  v=(m.mesh_vert[u:u+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[b])@r*1000
  sizes[g]=v
 return m,sizes
def plan(n,mode,k,old=False):
 m,vs=get(n);d=mj.MjData(m);tri=mode=='tripod';tip=False;side=mode=='side'
 gs=[18,2 if side else 3]+([7] if tri else [])
 ids=m.geom_bodyid[gs];ix=list(range(20,25))+[0,1,2,3]+([5,6,7,8] if tri else [])
 lo,hi=m.jnt_range[ix].T;rng=np.random.default_rng(1200+k)
 for sp in np.arange(0,.16,.005):
  d.qpos[[6,11]]=np.clip([sp,-sp],*m.jnt_range[[6,11]].T);mj.mj_fwdPosition(m,d)
  if not any(c.dist<0 and max(c.geom)<16 for c in d.contact):break
 off=[];dirs=[]
 for a,g in enumerate(gs):
  v=vs[g];z=v[:,2].max()
  if tip:normal=np.array([0,rng.uniform(.32,.85),1])
  elif g==2:normal=np.array([1,rng.uniform(0,.35),0])
  else:normal=np.array([(-.61 if a==1 else .61) if tri and a else 0,1,rng.uniform(-.06,.18)])
  normal=normal/np.linalg.norm(normal);dirs.append(normal)
  p=np.array([0,0,z*(.69 if tip else rng.uniform(.40,.65))])
  eq=ConvexHull(v).equations;den=eq[:,:3]@normal;vals=-(eq[:,:3]@p+eq[:,3])
  off.append(p+normal*(min(vals[den>0]/den[den>0])+15.7))
 off=np.array(off);dirs=np.array(dirs)
 def setq(x):
  d.qpos[ix]=x;d.qpos[4]=.65*d.qpos[3]
  if tri:d.qpos[9]=.65*d.qpos[8]
  mj.mj_kinematics(m,d)
  R=d.xmat[ids].reshape(-1,3,3);P=d.xpos[ids]*1000+(R@off[:,:,None])[:,:,0];N=(R@dirs[:,:,None])[:,:,0]
  return P,N
 target=np.array([rng.uniform(42,59),rng.uniform(30,37),rng.uniform(-8,14)])
 def cost(x):
  P,N=setq(x);r=N[0]+N[1:].mean(0)
  return np.concatenate(((P[1:]-P[0]).flatten(),r*4,x*.38,(P[0]-target)*.85))
 x=least_squares(cost,rng.uniform(lo,hi),bounds=(lo,hi),max_nfev=34,ftol=1e-4).x
 C=setq(x)[0].mean(0)
 def refine(y):
  P,N=setq(y[:-3]);c=y[-3:];d.qpos[25:28]=c/1000;mj.mj_fwdPosition(m,d)
  gap=[mj.mj_geomDistance(m,d,g,19,.2,None)*1000 for g in gs]
  bad=min([.0]+[min(0,a.dist-.0001) for a in d.contact if 19 not in a.geom or min(a.geom) not in gs])
  palm=min(mj.mj_geomDistance(m,d,g,19,.2,None)*1000 for g in [0,4,8,12])
  return np.r_[(palm-.18)*4,(np.array(gap)-.6)*4,bad*4000,(P-c).flatten()*.22,(N[0]+N[1:].mean(0))*1.8,y[:-3]*.1]
 y=least_squares(refine,np.r_[x,C],bounds=(np.r_[lo,C-25],np.r_[hi,C+25]),diff_step=1e-5,max_nfev=32,ftol=1e-4).x
 refine(y);initial=d.qpos.copy()
 cmd=d.qpos[:25].copy();f=np.empty(6);jac=np.zeros((3,m.nv));dist=np.zeros(6)
 for i,g in enumerate(gs):
  gap=mj.mj_geomDistance(m,d,g,19,.2,dist)
  mj.mj_jac(m,d,jac,None,dist[:3],m.geom_bodyid[g])
  u=jac[:,:25].T@((dist[3:]-dist[:3])/max(gap,.00001))
  cmd+=u*(max(0,gap)+(.002 if old else .0011 if mode=='side' else .0015))/max(u@u,.000001)
 return initial,np.clip(cmd,*m.jnt_range[:25].T),gs
from morphlab.manip import contact,run,score
def prep(arg):
 n,k=arg;ini,cmd,gs=plan(n,'pad',k);m,_=get(n);d=mj.MjData(m);d.qpos[:]=ini;mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return
 peak=0;tr=[]
 for s in range(500):
  if s<250:d.qpos[25:]=ini[25:];d.qvel[25:]=0
  t=min(1,s/200);d.ctrl[:]=ini[:25]+(cmd-ini[:25])*t*t*(3-2*t);mj.mj_step(m,d)
  F,p=contact(m,d);peak=max(p,peak);tr.append([*d.qpos,*F,p,*d.ctrl])
  if peak>.8 or np.linalg.norm(d.qpos[25:28]-ini[25:28])>.01:return
 f=np.array(tr)[-50:,32:51]
 if min(f[:,3].min(),f[:,18].min(),f[:,[0,4,8,12]].sum(1).min())<.01:return
 return m,d,gs
def check(arg):
 p=prep(arg)
 if not p:return
 m,d,gs=p
 for shift in [[.024,.009,0],[.018,.013,-.003]]:
  a,b=run(m,d,gs,np.zeros(3),np.array(shift),400)
  if len(a)==600 and min(a[-100:,35].min(),a[-100:,50].min())>.01:
   return [*arg,'pass',*score(a,d)]
 return [*arg,'start',*score(a,d)]
if __name__=='__main__':
 with Pool(20) as pool:
  for row in pool.imap(check,[(n,k) for n in hands for k in range(28)]):
   if row:print(*row,flush=True)

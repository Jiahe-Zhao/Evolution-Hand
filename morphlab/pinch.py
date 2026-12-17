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
 m,vs=get(n);d=mj.MjData(m);tri=mode=='tripod';tip=mode=='tip';side=mode=='side'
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
 def cost(x):
  P,N=setq(x);r=N[0]+N[1:].mean(0)
  return np.concatenate(((P[1:]-P[0]).flatten(),r*6,x*.38))
 x=least_squares(cost,rng.uniform(lo,hi),bounds=(lo,hi),max_nfev=34,ftol=1e-4).x
 C=setq(x)[0].mean(0)
 def refine(y):
  P,N=setq(y[:-3]);c=y[-3:];d.qpos[25:28]=c/1000;mj.mj_fwdPosition(m,d)
  gap=[mj.mj_geomDistance(m,d,g,19,.2,None)*1000 for g in gs]
  bad=min([.0]+[min(0,a.dist-.00025) for a in d.contact if 19 not in a.geom or min(a.geom) not in gs])
  return np.r_[(np.array(gap)-.6)*4,bad*4000,(P-c).flatten()*.22,(N[0]+N[1:].mean(0))*1.8,y[:-3]*.1]
 y=least_squares(refine,np.r_[x,C],bounds=(np.r_[lo,C-25],np.r_[hi,C+25]),diff_step=1e-5,max_nfev=15,ftol=1e-4).x
 refine(y);initial=d.qpos.copy()
 cmd=d.qpos[:25].copy();f=np.empty(6);jac=np.zeros((3,m.nv));dist=np.zeros(6)
 for i,g in enumerate(gs):
  gap=mj.mj_geomDistance(m,d,g,19,.2,dist)
  mj.mj_jac(m,d,jac,None,dist[:3],m.geom_bodyid[g])
  u=jac[:,:25].T@((dist[3:]-dist[:3])/max(gap,.00001))
  cmd+=u*(max(0,gap)+(.002 if old else .0011 if mode=='side' else .0015))/max(u@u,.000001)
 return initial,np.clip(cmd,*m.jnt_range[:25].T),gs
def run(arg,dim=4,old=False):
 n,mode,k=arg;m,vs=get(n);d=mj.MjData(m);m.geom_condim[19]=dim;ini,cmd,gs=plan(*arg,old);d.qpos[:]=ini;mj.mj_forward(m,d)
 fail=[*arg,0,'init',0,0,0,0,0]
 if any(c.dist<0 for c in d.contact):return fail
 peak=slip=0;trace=[];w=np.empty(6);other=0;good=0;nf=len(gs);metrics=[]
 for s in range(800):
  if s<300:d.qpos[25:]=ini[25:];d.qvel[25:]=0
  t=min(1,s/220);d.ctrl[:]=ini[:25]+(cmd-ini[:25])*t*t*(3-2*t);mj.mj_step(m,d)
  F=np.zeros(3);A=np.zeros(3)
  for j,c in enumerate(d.contact):
   if c.dist>=0:continue
   peak=max(peak,-c.dist*1000)
   if 19 not in c.geom:continue
   g=min(c.geom);mj.mj_contactForce(m,d,j,w)
   if g not in gs:
    if s>=300 and w[0]>.01:other+=1
    continue
   i=gs.index(g);F[i]+=w[0]
   if s>=700:
    b=m.geom_bodyid[g];R=d.xmat[b].reshape(3,3);p=(c.pos-d.xpos[b])@R*1000/vs[g].max(0);u=c.frame[:3]@R*(1 if c.geom[0]==g else -1)
    if mode=='tip':ok=p[2]>=.75 and u[2]>.4
    elif g==2:ok=p[0]>.42 and u[0]>.5
    else:ok=.15<p[2]<.8 and p[1]>.25 and u[1]>.3
    if ok:A[i]+=w[0]
  if s>=300:slip=max(slip,np.linalg.norm(d.qpos[25:28]-ini[25:28])*1000)
  if s>=700:
   good+=int(min(A[:nf])>.01);metrics.append(min(F[:nf]))
  trace.append([*d.qpos,*F,peak,slip])
  if slip>12:break
 reason='slip' if slip>10 else 'depth' if peak>.8 else 'extra' if other else 'loss' if min(metrics)<=.01 else 'zone' if good<100 else 'ok'
 if n in hands and dim==4 and not old:np.save(dest/f'{n}_{mode}_{k}.npy',np.array(trace,dtype='f'))
 return [*arg,int(reason=='ok'),reason,peak,slip,other,good,min(metrics,default=0)]
def batch(names,file,K=10):
 with Pool(22) as pool,open(dest/file,'w') as f:
  w=csv.writer(f);w.writerow('name mode trial passed reason peak slip extra valid_ms minN'.split())
  for row in pool.imap(run,[(n,h,k) for n in names for h in modes for k in range(K)],chunksize=2):w.writerow(row);f.flush()
def compare(arg):
 return [*arg,*[run(arg,d,o)[3] for d,o in [(3,True),(3,False),(4,True),(4,False)]]]
if __name__=='__main__':
 names=[r['name'] for r in csv.DictReader(open('results/p2native/paths.csv'))]
 assert len(set(names))==91
 with Pool(22) as pool,open(dest/'compare.csv','w') as f:
  w=csv.writer(f);w.writerow(['name','mode','trial','3old','3new','4old','4new'])
  for row in pool.imap(compare,[(n,h,k) for n in hands for h in modes for k in range(10)]):w.writerow(row)
 batch(names,'all.csv',12)

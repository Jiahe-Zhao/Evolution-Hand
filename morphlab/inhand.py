from morphlab.pinch import *
from scipy.spatial.transform import Rotation
import copy
folder=Path('results/inhand');folder.mkdir(exist_ok=True)
def read(f):return list(csv.DictReader(open(f)))
passed=read(dest/'all.csv')+read(dest/'repeat.csv')
def pick(n,h):
 return [int(r['trial']) for r in sorted(passed,key=lambda r:float(r['slip'])) if r['name']==n and r['mode']==h and r['passed']=='1']
def contact(m,d):
 F=np.zeros(20);w=np.zeros(6);peak=0
 for j,c in enumerate(d.contact):
  if c.dist>=0:continue
  peak=max(peak,-1000*c.dist)
  if 19 not in c.geom:continue
  mj.mj_contactForce(m,d,j,w);F[min(c.geom)]+=w[0]
 return F,peak
def start(n,h,k):
 m,_=get(n);d=mj.MjData(m);ini,cmd,gs=plan(n,h,k);d.qpos[:]=ini
 for s in range(800):
  if s<300:d.qpos[25:]=ini[25:];d.qvel[25:]=0
  t=min(1,s/220);d.ctrl[:]=ini[:25]+(cmd-ini[:25])*t*t*(3-2*t);mj.mj_step(m,d)
 return m,d,gs
def vecs(m,d,gs):
 data=[];J=np.zeros((3,m.nv));dist=np.zeros(6)
 for g in gs:
  gap=mj.mj_geomDistance(m,d,g,19,.2,dist)
  mj.mj_jac(m,d,J,None,dist[:3],m.geom_bodyid[g])
  sl=slice(g//4*5,g//4*5+5);v=dist[:3]-d.geom_xpos[19];u=-v/np.linalg.norm(v)
  data.append((sl,J[:,sl].copy(),u,gap))
 return data
def move(m,d,gs,axis=np.zeros(3),shift=np.zeros(3),duration=750,hold=200,kind='rotate',gain=.04):
 d=copy.copy(d);tr=[];p=d.qpos[25:28].copy();q=Rotation.from_quat(np.roll(d.qpos[28:],-1));t0=d.ctrl.copy()
 for s in range(duration+hold):
  F,peak=contact(m,d)
  if s%5==0 and s<duration:
   t=s/duration;scale=(6*t*(1-t))*5/duration;v=shift*scale;w=axis*scale
   for g,(sl,J,u,gap) in zip(gs,vecs(m,d,gs)):
    A=J@J.T+np.eye(3)*.000025
    corr=np.clip((.45-F[g])*gain+max(0,gap)*35,-.05,.08)*.005
    dp=v+np.cross(w,-u*.015)+corr*u
    delta=J.T@np.linalg.solve(A,dp)
    d.ctrl[sl]=np.clip(d.ctrl[sl]+np.clip(delta,-.03,.03),*m.jnt_range[sl].T)
  mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
  if peak>.8 or np.linalg.norm(d.qpos[25:28]-p)>.09 or F.sum()<.01:break
 a=np.array(tr);rot=(Rotation.from_quat(np.roll(a[-1,28:32],-1))*q.inv()).as_rotvec(degrees=True)
 return a,d,rot
def demo(arg):
 n,h,ax=arg;k=pick(n,h)[0];m,d,gs=start(n,h,k);a,_,rot=move(m,d,gs,axis=np.array(ax))
 return [n,h,ax,len(a),rot.round().tolist(),((a[-1,25:28]-d.qpos[25:28])*1000).round().tolist(),a[:,52].max().round(2),a[-1,32+np.array(gs)].round(2).tolist()]
if __name__=='__main__':
 with Pool(18) as pool:
  for r in pool.map(demo,[(n,h,v.tolist()) for n in hands[:2] for h in ['tip','pad','tripod'] for v in np.vstack((np.eye(3),-np.eye(3)))*1.6]):print(*r)

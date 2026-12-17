from morphlab.inhand import *
def run(m,d,gs,axis,shift,T=500,hold=200,gain=.065):
 d=copy.copy(d);tr=[];p=d.qpos[25:28].copy();q=Rotation.from_quat(np.roll(d.qpos[28:],-1));peak=0
 for s in range(T+hold):
  F,_=contact(m,d)
  if s%5==0 and s<T:
   t=s/T;scale=(6*t*(1-t))*5/T;w=axis*scale
   v=shift*scale+np.clip((p+shift*(t*t*(3-2*t))-d.qpos[25:28])*.065,-.00045,.00045)
   for g,(sl,J,u,gap) in zip(gs,vecs(m,d,gs)):
    A=J@J.T+np.eye(3)*.000009
    corr=np.clip((.55-F[g])*gain+max(0,gap)*50,-.04,.1)*.005
    dp=v+np.cross(w,-u*m.geom_size[19,0])+corr*u
    delta=np.zeros(5);free=np.ones(5,bool)
    for _ in range(5):
     K=J[:,free];delta[free]=K.T@np.linalg.solve(K@K.T+np.eye(3)*.000009,dp-J[:,~free]@delta[~free])
     cand=d.ctrl[sl]+delta;clip=np.clip(cand,*m.jnt_range[sl].T);err=abs(cand-clip)*free
     if max(err)<1e-7:break
     j=err.argmax();free[j]=False;delta[j]=clip[j]-d.ctrl[sl][j]
    d.ctrl[sl]=np.clip(d.ctrl[sl]+np.clip(delta,-.04,.04),*m.jnt_range[sl].T)
  mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
  if peak>.8 or np.linalg.norm(d.qpos[25:28]-p)>.09:break
 return np.array(tr),d
def score(a,base):
 r=Rotation.from_quat(np.roll(a[:,28:32],-1,axis=1))*Rotation.from_quat(np.roll(base.qpos[28:],-1)).inv()
 x=(a[-1,25:28]-base.qpos[25:28])*1000
 F=a[-100:,32:51];Fs=np.stack([F[:,4*i+1:4*i+4].sum(1) for i in range(4)]+[F[:,16:].sum(1),F[:,::4][:,:4].sum(1)],1)
 return [len(a),*x.round(1),*r.as_rotvec(degrees=True)[-1].round(),round(a[:,52].max(),3),*Fs.min(0).round(2)]
from morphlab.pre2 import prep
def attempt(arg):
 b=prep(arg)
 if not b:return
 m,d,gs=b;best=[0]
 for pitch,roll in [(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)]:
  a,e=run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
  F=a[-100:,[32,36,40,44]].sum(1)
  if len(a)==540 and min(F)>.01 and min(a[-100:,50])>.01:
   return [*arg,pitch,roll,*score(a,d)]
 return [*arg]
if __name__=='__main__':
 with Pool(20) as pool:
  for r in pool.imap(attempt,[(n,k) for n in hands for k in range(24)]):
   if r:print(*r,flush=True)

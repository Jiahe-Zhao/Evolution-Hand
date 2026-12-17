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
    dp=v+np.cross(w,-u*.015)+corr*u
    delta=J.T@np.linalg.solve(A,dp)
    d.ctrl[sl]=np.clip(d.ctrl[sl]+np.clip(delta,-.04,.04),*m.jnt_range[sl].T)
  mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
  if peak>.8 or np.linalg.norm(d.qpos[25:28]-p)>.09 or F.sum()<.01:break
 return np.array(tr),d
def score(a,base):
 r=Rotation.from_quat(np.roll(a[:,28:32],-1,axis=1))*Rotation.from_quat(np.roll(base.qpos[28:],-1)).inv()
 x=(a[-1,25:28]-base.qpos[25:28])*1000
 F=a[-100:,32:51];Fs=np.stack([F[:,4*i+1:4*i+4].sum(1) for i in range(4)]+[F[:,16:].sum(1),F[:,::4][:,:4].sum(1)],1)
 return [len(a),*x.round(1),*r.as_rotvec(degrees=True)[-1].round(),round(a[:,52].max(),3),*Fs.min(0).round(2)]
def check(arg):
 n,h,k,mode=arg;m,d,gs=start(n,h,k)
 w,v=(np.array([0,0,mode]),np.zeros(3)) if mode else (np.zeros(3),np.array([-.05,-.02,.02]))
 a,b=run(m,d,gs,w,v);return [n,h,k,mode,*score(a,d)]
if __name__=='__main__':
 with Pool(20) as pool:
  for row in pool.map(check,[(n,h,k,m) for n in hands for h in ['tip','pad'] for k in pick(n,h)[:3] for m in [-1,1,-3.5,3.5,0]]):print(*row)

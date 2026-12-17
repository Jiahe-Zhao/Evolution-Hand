from morphlab.bounded import *
def handoff(m,d,gs,first,amp):
 d=copy.copy(d);tr=[];cmd=d.ctrl.copy();delta=[]
 for g,(sl,J,u,gap) in zip(gs,vecs(m,d,gs)):
  v=J.T@u;delta.append((sl,-v*amp/(v@v)))
 for s in range(900):
  t=max(0,min(1,(s-200)/190));f=min(1,s/110)*(1-t);b=min(1,max(0,(s-470)/160))
  d.ctrl[:]=cmd
  for idx,k in [(first,f),(3-first,b)]:
   sl,dq=delta[idx];d.ctrl[sl]=np.clip(cmd[sl]+dq*k,*m.jnt_range[sl].T)
  mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
  if peak>.8 or F.sum()<.01:break
 return np.array(tr)
def transfer(a,first):
 if len(a)<900:return [0,0,0]
 f=a[:,[35,39,50]];old=2-first;new=first-1
 return [sum((f[120:200,old]>.01)&(f[120:200,new]<.01)&(f[120:200,2]>.01)),sum((f[380:500,:]>.01).all(1)),sum((f[-100:,old]<.01)&(f[-100:,new]>.01)&(f[-100:,2]>.01))]
def flip(m,d,gs,axis,speed=480):
 a,d1=run(m,d,gs,axis,np.zeros(3),speed,60)
 if len(a)!=speed+60:return a,0
 b,d2=run(m,d1,gs,-axis*2.2,np.zeros(3),int(speed*1.6),200)
 return np.vstack([a,b]),len(a)
def worker(arg):
 n,h,k,v=arg;m,d,gs=start(n,h,k)
 if h=='tripod':
  a=handoff(m,d,gs,*v);return [n,h,k,v,len(a),*transfer(a,v[0])]
 a,j=flip(m,d,gs,np.array(v))
 if j:return [n,h,k,v,len(a),*score(a[j:],d)[1:4],round((Rotation.from_quat(np.roll(a[-1,28:32],-1))*Rotation.from_quat(np.roll(a[j-1,28:32],-1)).inv()).magnitude()*57.3,1)]
if __name__=='__main__':
 jobs=[(n,'tripod',k,(i,v)) for n in hands for k in pick(n,'tripod')[:2] for i in (1,2) for v in [.001,.002,.004]]
 jobs+=[(n,h,pick(n,h)[0],v) for n in hands for h in ['tip','pad'] for v in [[0,0,-1.4],[0,0,1.4],[1.4,0,0],[-1.4,0,0],[0,-1.5,0],[0,1.5,0]]]
 with Pool(20) as pool:
  for r in pool.imap(worker,jobs):
   if r:print(*r)

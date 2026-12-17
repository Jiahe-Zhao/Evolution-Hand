from morphlab.p2ik import *
def plan(case):
 n,i=case;m,d,lift,gs,ids,vs=setup(n,i);a=6+i*5
 ix=[26,27,28,29,30,a,a+1,a+2,a+3];lo,hi=m.jnt_range[ix].T
 scores=np.load(out/f'{n}_{i}.npy');dist=np.empty(6);size=np.array([v.max(0) for v in vs]);res=[]
 def fun(x):
  d.qpos[ix]=x;d.qpos[a+4]=.65*x[-1];mj.mj_fwdPosition(m,d)
  gap=mj.mj_geomDistance(m,d,*gs,.2,dist)*1000
  r=d.xmat[ids].reshape(2,3,3)
  uv=np.einsum('bi,bij->bj',(dist.reshape(2,3)-d.xpos[ids])*1000,r)/size
  other=max([0]+[-1000*c.dist for c in d.contact if min(c.geom)>=6 and max(c.geom)<25 and set(c.geom)!=set(gs)])
  return np.r_[gap+1,other*2,np.minimum(0,uv[:,1]-.48)*5,np.minimum(0,uv[:,2]-.3)*4,np.maximum(0,abs(uv[:,0])-.62)*4,.25*x]
 for j in np.argsort(scores[:,0]+abs(scores[:,1])+scores[:,2])[:14]:
  q=scores[j,3:];x=least_squares(fun,q[ix],bounds=(lo,hi),diff_step=1e-4,max_nfev=25,ftol=1e-4).x
  cost=np.linalg.norm(fun(x));q=d.qpos[:32].copy();q[:3]=0
  res.append([cost,*q])
 np.save(out/f'{n}_{i}r.npy',res);print(case,min(x[0] for x in res),flush=True)
if __name__=='__main__':
 with Pool(12) as p:p.map(plan,cases)

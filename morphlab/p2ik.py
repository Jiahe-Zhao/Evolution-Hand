import numpy as np,mujoco as mj
from pathlib import Path
from scipy.optimize import least_squares
from multiprocessing import Pool
out=Path('results/ik2');out.mkdir(exist_ok=True,parents=True)
cases=[(n,i) for n in ['H00','S044','S124'] for i in range(4)]
def setup(n,i):
 m=mj.MjModel.from_binary_path(('results/gen8/' if n=='H00' else 'results/stress128/')+n+'/scene.mjb')
 m.opt.timestep=.001;m.opt.gravity[:]=[0,0,-9.81];m.geom_gap[:6]=.0008;m.geom_gap[25:]=.0008
 d=mj.MjData(m);mj.mj_fwdPosition(m,d);lift=d.xaxis[:3,2].copy()*.14;d.qpos[:3]=lift
 gs=[24,9+i*4];ids=m.geom_bodyid[gs];vs=[]
 for g,b in zip(gs,ids):
  l=m.geom_dataid[g];u=m.mesh_vertadr[l];v=(m.mesh_vert[u:u+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[b])@d.xmat[b].reshape(3,3)*1000;vs.append(v)
 return m,d,lift,gs,ids,vs
def solve(case):
 n,i=case;m,d,lift,gs,ids,vs=setup(n,i);a=6+i*5
 ix=[26,27,28,29,30,a,a+1,a+2,a+3];lo,hi=m.jnt_range[ix].T
 rng=np.random.default_rng(322+i);res=[]
 def fk(x):
  d.qpos[ix]=x;d.qpos[a+4]=.65*x[-1];mj.mj_kinematics(m,d)
  return d.xmat[ids].reshape(2,3,3)
 def fun(x):
  r=fk(x);p=d.xpos[ids]*1000+(r@pads[:,:,None])[:,:,0];u=r[:,:,1]
  return np.r_[p[0]-p[1],4*(u[0]+u[1]),.25*x]
 for j in range(64):
  pads=[]
  for v in vs:
   z=rng.uniform(.34,.8)*v[:,2].max();sub=v[np.argsort(abs(v[:,2]-z))[:80]]
   pads.append([0,sub[:,1].max()-.25,z])
  pads=np.array(pads)
  x=least_squares(fun,rng.uniform(lo,hi),bounds=(lo,hi),max_nfev=65,ftol=1e-5).x
  cost=np.linalg.norm(fun(x));q=d.qpos[:32].copy();q[:3]=0
  mj.mj_fwdPosition(m,d);gap=1000*mj.mj_geomDistance(m,d,*gs,.15,None)
  other=max([0]+[-1000*c.dist for c in d.contact if min(c.geom)>=6 and max(c.geom)<25 and set(c.geom)!=set(gs)])
  res.append([cost,gap,other,*q])
 np.save(out/f'{n}_{i}.npy',res);r=np.array(res);print(case,r[:,:3].min(0),np.sum((r[:,2]<.8)&(np.abs(r[:,1])<2)),flush=True)
if __name__=='__main__':
 with Pool(12) as p:p.map(solve,cases)

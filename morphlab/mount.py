from pathlib import Path
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation as R
from multiprocessing import Pool
out=Path('results/morphlab')
a=np.load(out/'audit.npz');qs=a['q'];ref=a['z'].max((1,2))
def run(case):
 key,x=case;m=mj.MjModel.from_binary_path(str(out/'hand.mjb'));m.jnt_range[[7,12,17,22]]=0
 d=mj.MjData(m);mj.mj_fwdPosition(m,d)
 palm=d.xmat[8].reshape(3,3).copy();origin=d.xpos[8].copy()
 if key in ['X','Y','Z']:m.body_pos[29,'XYZ'.index(key)]+=x*.001
 if key in ['Ax','Ay']:m.jnt_pos[28,'xy'.index(key[1])]+=x*.001
 if key in ['Yaw','Pitch']:
  rot=R.from_euler('y' if key=='Yaw' else 'x',x,degrees=True)
  m.body_quat[29]=np.roll((rot*R.from_quat(np.roll(m.body_quat[29],-1))).as_quat(),1)
  m.body_pos[29]+=m.jnt_pos[26]-rot.apply(m.jnt_pos[26])
 ids=[33,13,18,23,28];local=[]
 for b in ids:
  g=m.body_geomadr[b];k=m.geom_dataid[g];start=m.mesh_vertadr[k];v=m.mesh_vert[start:start+m.mesh_vertnum[k]]@R.from_quat(np.roll(m.geom_quat[g],-1)).as_matrix().T+m.geom_pos[g]
  score=v[:,1]+.55*v[:,2];local.append(v[score>=np.quantile(score,.97)].mean(0))
 p=[];n=[];z=[]
 for q in qs:
  d.qpos[:32]=q;mj.mj_fwdPosition(m,d)
  mat=d.xmat[ids].reshape(-1,3,3)
  p.append((d.xpos[ids]+np.einsum('nij,nj->ni',mat,local)-origin)@palm*1000)
  n.append(mat@np.array([0,1,.55])/np.hypot(1,.55)@palm)
  g=d.contact.geom[d.contact.dist<0];b=m.geom_bodyid[g];dep=-1000*d.contact.dist[d.contact.dist<0]
  z.append(dep[(b.min(1)>0)&(b.max(1)<=34)].max(initial=0))
 z=np.array(z);p=np.array(p);n=np.array(n)
 if key=='Base':assert np.max(abs(z-ref))<1e-5
 np.savez(out/f'mount/{key}{x}.npz',z=z,p=p,n=n)
 print(key,x,(z>.8).sum(),flush=True)
if __name__=='__main__':
 (out/'mount').mkdir(exist_ok=True)
 run(('Base',0))
 cases=[(k,x) for k in ['X','Y','Z','Ax','Ay','Yaw','Pitch'] for x in ([-4,-2,2,4] if k.startswith('A') else [-15,-10,-5,5,10,15] if len(k)>2 else [-6,-4,-2,2,4,6])]
 with Pool(10) as pool:pool.map(run,cases)

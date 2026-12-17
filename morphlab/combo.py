import numpy as np,mujoco as mj
from pathlib import Path
from multiprocessing import Pool
out=Path('results/morphlab');a=np.load(out/'audit.npz');qs=a['q']
def test(case):
 k,x=case
 m=mj.MjModel.from_binary_path(str(out/f'ridge{k}.mjb'));m.body_pos[29,0]+=x*.001;d=mj.MjData(m);p=np.zeros(6);arr=[]
 for q in qs:
  d.qpos[:32]=q;mj.mj_fwdPosition(m,d)
  mask=d.contact.dist<0;b=d.contact.geom[mask];z=-1000*d.contact.dist[mask];r=[z[(b.min(1)>=6)&(b.max(1)<25)].max(initial=0),z[(np.sort(b)==[7,22]).all(1)].max(initial=0)]
  for g in (9,13,17,21):
   gap=mj.mj_geomDistance(m,d,24,g,.3,p)
   pt=(p[:3]-d.geom_xpos[24])@d.xmat[33].reshape(3,3)
   pi=(p[3:]-d.geom_xpos[g])@d.xmat[m.geom_bodyid[g]].reshape(3,3)
   r.extend([gap*1000,pt[1]*1000,pi[1]*1000,pt[2]*1000,pi[2]*1000,*(((p[:3]+p[3:])/2-d.xpos[8])@d.xmat[8].reshape(3,3)*1000)])
  arr.append(r)
 arr=np.array(arr);np.save(out/f'combo{k}_{x}.npy',arr)
 print(case,(arr[:,:2]>.8).sum(0),arr[590,:2],flush=True)
if __name__=='__main__':
 with Pool(9) as pool:pool.map(test,[(k,x) for k in (0,2,3) for x in (0,-2,-4)])

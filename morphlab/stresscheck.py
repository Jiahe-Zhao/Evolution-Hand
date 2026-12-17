from pathlib import Path
import numpy as np,mujoco as mj,json,sys
root=Path('results/'+sys.argv[1])
a=np.load('results/morphlab/audit.npz');b=np.load('results/morphlab/rt0.npy')
valid=(a['z'].max((1,2))<.0001)&(b[:,2]>0)&(b[:,3]>0)&(b[:,4]>0)
opp=a['q'][np.argmin(np.where(valid,b[:,2],999))]
curl=np.zeros(32);curl[26]=-.55
for i in [8,13,18,23]:curl[i:i+3]=[.55,.8,.52]
for p in sorted(root.glob('S*/report.json')):
 path=p.parent
 if (path/'check.json').exists() or not (path/'status.json').exists():continue
 m=mj.MjModel.from_binary_path(str(path/'scene.mjb'));d=mj.MjData(m);s=np.load(path/'skin.npz')
 names=list(s['bone_names']);rest=s['rest_body_q'];mj.mj_fwdPosition(m,d)
 from scipy.spatial.transform import Rotation as R
 err=[]
 for i in range(6,25):
  j=m.geom_bodyid[i];k=names.index(m.body(j).name.split('Geometry_')[-1])
  err.append(np.linalg.norm((d.xpos[j]-d.xpos[8])@d.xmat[8].reshape(3,3)-R.from_quat(rest[7,3:]).inv().apply(rest[k,:3]-rest[7,:3]))*1000)
 inertia=m.body_inertia[1:35];nz=m.body_mass[1:35]>0
 phys=bool(np.all(inertia[nz]>0) and np.all(2*inertia[nz].max(1)<=inertia[nz].sum(1)+1e-10) and np.isfinite(s['vertices']).all())
 def pen(q):
  d.qpos[:32]=q;mj.mj_fwdPosition(m,d)
  return max([(0,'none')]+[(-float(c.dist)*1000,'/'.join(m.body(m.geom_bodyid[g]).name.split('Geometry_')[-1] for g in c.geom)) for c in d.contact if min(c.geom)>=6 and max(c.geom)<25])
 z,pair=pen(np.zeros(32))
 spread=np.zeros(32);spread[[7,12,17,22]]=np.array([1,1/3,-1/3,-1])*m.jnt_range[7,1]
 def span(q):
  pen(q);return np.linalg.norm(d.xpos[13]-d.xpos[28])
 if span(-spread)>span(spread):spread=-spread
 tests=[max(pen(q*t)[0] for t in np.linspace(0,1,21)) for q in (spread,curl,opp)]
 result=dict(neutral=z,pair=pair,err=max(err),physical=phys,spread=tests[0],curl=tests[1],opp=tests[2],legal=bool(z<=.8 and phys and max(err)<.01))
 (path/'check.json').write_text(json.dumps(result))
print('checked',len(list(root.glob('S*/check.json'))))

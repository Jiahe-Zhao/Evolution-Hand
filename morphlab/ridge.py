from morphlab.split import *
import ax50_hand_vnext.thumb_appearance as thumb
from scipy.spatial.transform import Rotation as R
original=thumb.thumb_vertices
def shape(mm):
 def apply(s,side):
  v,report=original(s,side);f=s['faces'].reshape(-1,3)
  b=list(s['bone_names']).index('link_1_0');r=s['rest_body_q'][b];rot=R.from_quat(r[3:])
  x=rot.inv().apply(v-r[:3])*1000
  w=(s['weights']*(s['bone_indices']==b)).sum(1)
  norm=lambda a:np.linalg.norm(a,axis=1)
  direction=np.array([-.8,-.25,.48]);direction/=np.linalg.norm(direction)
  amp=np.exp(-.5*(((x-[-20,-5,38])/[12,13,12])**2).sum(1))
  owner=s['bone_indices'][np.arange(len(v)),s['weights'].argmax(1)]
  fixed=np.isin(owner,[j for j,name in enumerate(s['bone_names']) if not str(name).endswith('_0') and str(name)!='link_1_1'])
  from scipy.spatial import cKDTree
  t=np.clip(cKDTree(x[fixed]).query(x)[0]/8,0,1);amp*=t*t*(3-2*t)
  amp/=amp.max()
  delta=-amp[:,None]*rot.apply(direction)*mm*.001
  normal=lambda y:np.cross(y[f[:,1]]-y[f[:,0]],y[f[:,2]]-y[f[:,0]])
  n=normal(v);y=v+delta
  for _ in range(100):
   bad=(normal(y)*n).sum(1)<.12*(n*n).sum(1)
   if not bad.any():break
   delta[np.unique(f[bad])]*=.85;y=v+delta
  assert not bad.any()
  owner=s['bone_indices'][np.arange(len(v)),s['weights'].argmax(1)]
  assert np.array_equal(y[fixed],v[fixed])
  np.save(out/f'ridge{mm}.npy',rot.inv().apply(y[owner==b]-r[:3])*1000)
  print('shape',mm,norm(delta).max()*1000,(norm(delta)>.0001).sum(),_,flush=True)
  return y,report
 return apply
for k in range(5):
 with patch.object(thumb,'thumb_vertices',shape(k)):
  e=env.MineralV3Multi5GPUEnv('pebble07',num_envs=2)
 m=e.solver.mj_model;m.jnt_range[[7,12,17,22]]=0
 if not k:base=m
 for name in 'body_pos body_mass body_inertia jnt_range jnt_pos jnt_axis exclude_signature'.split():assert np.array_equal(getattr(base,name),getattr(m,name))
 mj.mj_saveModel(m,str(out/f'ridge{k}.mjb'))

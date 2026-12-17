"""Mineral V3 8D left-hand generator. Fixed link masses and drive budget."""
from morphlab.p0 import MineralV3Multi5GPUEnv, newton, wp, np, torch
from scipy.spatial.transform import Rotation as R
from scipy.sparse import coo_matrix,diags
from pathlib import Path
from unittest.mock import patch
import env_multi9_gpu as env, trimesh, mujoco as mj, json, argparse
from ax50_hand_vnext.visual import PrototypeVisualSkin
KEYS='thumb fingers width radius ratio mount_mm angle_deg lateral_deg'.split()
BASE=np.array([1,1,1,1,1,0,0,10.])
LO=[.75,.75,.75,.75,.8,-10,-25,0]
HI=[1.3,1.3,1.3,1.25,1.2,10,25,30]
factory=env._build_template
def modify(b,h,g):
 th,long,width,radius,ratio,offset,angle,lat=g
 s=h.skin_arrays;names=list(s['bone_names']);old=s['rest_body_q'].astype(float);rest=old.copy()
 ids=s['bone_indices'];weights=s['weights'];owner=ids[np.arange(len(ids)),weights.argmax(1)]
 v=s['vertices'].astype(float);dv=np.zeros_like(v);f=s['faces'].reshape(-1,3)
 scales=np.ones((len(old),3));joints={str(l).split('/')[-1]:j for j,l in enumerate(b.joint_label)}
 def shift(j,delta,rot=R.identity()):
  t=np.array(list(b.joint_X_p[j]));b.joint_X_p[j]=wp.transform(wp.vec3(*(t[:3]+delta)),wp.quat(*(rot*R.from_quat(t[3:])).as_quat()))
 palm=R.from_quat(old[names.index('link_palm'),3:])
 def pos(n):return old[names.index(n),:3]
 center=np.mean([pos(f'link_{i}_1')[2] for i in range(2,6)])
 for i in range(1,6):
  prefix=f'link_{i}_';bi=names.index(prefix+'0')
  if i==1:
   a=R.from_euler('y',angle,degrees=True);turn=palm*a*palm.inv()
   t=np.array([offset,0,.015*offset**2])*.001
   shift(joints['thumb_sweep'],t,a)
   pivot=pos('link_1_0')
   for n in ['thumb_cmc_base','thumb_cmc_rollbase','link_1_0','link_1_1','link_1_2']:
    z=names.index(n);rest[z,:3]=pivot+palm.apply(t)+turn.apply(old[z,:3]-pivot)
    rest[z,3:]=(turn*R.from_quat(old[z,3:])).as_quat()
  else:
   delta=np.array([0,0,(width-1)*(pos(prefix+'1')[2]-center)])
   shift(joints[f'arch_{i}'],palm.inv().apply(delta))
   for k in range(4):rest[names.index(prefix+str(k)),:3]+=delta
   j=joints[f'digit_{i}_abduct'];u=b.joint_qd_start[j]
   b.joint_limit_lower[u]=-np.deg2rad(lat);b.joint_limit_upper[u]=np.deg2rad(lat)
  count=2 if i==1 else 3
  seg=[names.index(prefix+str(k)) for k in range(1,count+1)]
  lengths=[np.linalg.norm(old[y,:3]-old[x,:3]) for x,y in zip(seg,seg[1:])]
  fractions=[th] if i==1 else [long*ratio,long*(1+(1-ratio)*lengths[0]/lengths[1])]
  fractions.append(th if i==1 else long)
  for k,z in enumerate(seg):
   scales[z]=[radius,radius,fractions[k]]
   if k+1<len(seg):
    j=joints[f'digit_{i}_flex_{k+2}'];p=np.array(list(b.joint_X_p[j]))[:3]
    shift(j,p*(fractions[k]-1))
    rest[seg[k+1],:3]=rest[z,:3]+R.from_quat(rest[z,3:]).apply(p*fractions[k])
 for z in np.unique(ids):
  w=(weights*(ids==z)).sum(1);mask=w>0
  local=R.from_quat(old[z,3:]).inv().apply(v[mask]-old[z,:3])
  dv[mask]+=w[mask,None]*(R.from_quat(rest[z,3:]).apply(local*scales[z])+rest[z,:3]-v[mask])
 def normals(x):return np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])
 base=normals(v);edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);u,w=edges.T
 A=coo_matrix((np.ones(len(u)),(u,w)),shape=(len(v),len(v))).tocsr();A=A+A.T;A=diags(1/np.maximum(1,np.array(A.sum(1)).ravel()))@A
 for iteration in range(61):
  bad=(base*normals(v+dv)).sum(1)<.1*(base*base).sum(1)
  if not bad.any():break
  if iteration<10:
   ind=np.unique(f[bad]);dv[ind]=.5*(dv[ind]+(A@dv)[ind])
  elif iteration>=15:
   from scipy.spatial import cKDTree
   tree=cKDTree(v)
   for point in v[f[bad]].mean(1)[:30]:
    r=.002+iteration*.0001;ii=tree.query_ball_point(point,r)
    w=np.maximum(0,1-np.linalg.norm(v[ii]-point,axis=1)/r)**2
    dv[ii]+=w[:,None]*(np.average(dv[ii],0,weights=w)-dv[ii])
  else:
   for _ in range(5):dv=.5*(dv+A@dv)
 if bad.any():raise ValueError(f'{bad.sum()} unsafe triangles')
 s['vertices']=h.skin_rest_vertices=v+dv;s['rest_body_q']=rest
 for item in h.skin_manifest:
  z=names.index(item['body']);i=h.body_names.index(item['body']);sel=owner==z
  local=R.from_quat(rest[z,3:]).inv().apply((v+dv)[sel]-rest[z,:3])
  hull=trimesh.convex.convex_hull(local)
  b.shape_source[item['shape']]=newton.Mesh(vertices=np.asarray(hull.vertices,np.float32),indices=np.asarray(hull.faces,np.int32).ravel())
  S=np.diag(scales[z]);I=np.array(list(b.body_inertia[i])).reshape(3,3);C=S@(.5*np.trace(I)*np.eye(3)-I)@S
  I=np.trace(C)*np.eye(3)-C
  b.body_com[i]=wp.vec3(*(S@np.array(list(b.body_com[i]))))
  b.body_inertia[i]=wp.mat33(*I.flat);b.body_inv_inertia[i]=wp.mat33(*np.linalg.inv(I).flat)
def create(g):
 g=np.asarray(g,float)
 if g.shape!=(8,) or not np.all((g>=LO)&(g<=HI)):raise ValueError(g)
 cache={}
 def template(*args,**kw):
  b,h,meta=factory(*args,**kw)
  if not np.array_equal(g,BASE):modify(b,h,g)
  cache['h']=h
  return b,h,meta
 with patch.object(env,'_build_template',template):
  e=MineralV3Multi5GPUEnv('pebble07',num_envs=2,rand_xyz_m=0,rand_rot_rad=0,rand_finger_rad=0)
 return e,cache['h']
def export(g,path):
 e,h=create(g);m=e.solver.mj_model;s=h.skin_arrays
 orig=mj.MjModel.from_binary_path('results/morphlab/hand.mjb')
 for key in 'body_mass jnt_actfrcrange exclude_signature'.split():assert np.array_equal(getattr(orig,key),getattr(m,key)),key
 if np.array_equal(g,BASE):
  for key in 'body_pos body_quat body_inertia jnt_range jnt_axis mesh_vert geom_pos'.split():assert np.array_equal(getattr(orig,key),getattr(m,key)),key
 d=mj.MjData(m);mj.mj_fwdPosition(m,d)
 pen=max([0]+[-1000*c.dist for c in d.contact if min(c.geom)>=6 and max(c.geom)<25])
 def dist(i,j):return float(np.linalg.norm(d.xpos[i]-d.xpos[j])*1000)
 for _ in range(5):
  obs,r,*_=e.step(torch.zeros((2,e.act_dim),device='cuda'));assert torch.isfinite(obs).all() and torch.isfinite(r).all()
 path.mkdir(parents=True,exist_ok=True)
 mj.mj_saveModel(m,str(path/'scene.mjb'));np.savez_compressed(path/'skin.npz',**s)
 data=dict(genome=dict(zip(KEYS,map(float,g))),thumb_mm=dist(32,33),index_mm=dist(11,12),width_mm=dist(11,26),lateral=float(np.rad2deg(m.jnt_range[7,1])),pen_mm=pen,mass=float(m.body_mass[1:35].sum()),gpu_steps=5)
 (path/'report.json').write_text(json.dumps(data,indent=2));print('DONE',path,data,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--genes',type=float,nargs=8);p.add_argument('--name',default='custom')
 args=p.parse_args();root=Path('results/gen8')
 if args.genes:export(args.genes,root/args.name)
 else:
  for j,(i,x) in enumerate([(0,1),(0,1.1),(0,.9),(1,1.1),(1,.9),(2,1.1),(2,.9),(3,1.1),(4,1.1),(5,-4),(6,10),(7,15)]):
   g=BASE.copy();g[i]=x
   try:export(g,root/f'H{j:02d}')
   except Exception:
    import traceback;traceback.print_exc()

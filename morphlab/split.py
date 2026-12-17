from morphlab.p0 import *
import env_multi9_gpu as env, mujoco as mj, time, trimesh
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from unittest.mock import patch
out=Path('results/morphlab')
ref=np.load(out/'audit.npz');qs=ref['q']
orig=env.PrototypeHand._build
def build(k):
 def wrap(self,iterations,indent,gravity,scene_builder):
  def scene(b):
   s=self.skin_arrays;name='link_1_0';bone=list(s['bone_names']).index(name)
   own=s['bone_indices'][np.arange(len(s['vertices'])),s['weights'].argmax(1)]==bone
   r=s['rest_body_q'][bone];v=Rotation.from_quat(r[3:]).inv().apply(s['vertices']-r[:3])
   f=s['faces'].reshape(-1,3);f=f[own[f].all(1)]
   src=next(i['shape'] for i in self.skin_manifest if i['body']==name)
   groups=[np.where(own)[0]]
   if k>1:
    axis=np.linalg.svd(v[own]-v[own].mean(0),full_matrices=False)[2][0]
    groups=[np.unique(a) for a in np.array_split(f[np.argsort(v[f].mean(1)@axis)],k)]
    for i in np.setdiff1d(np.where(own)[0],np.concatenate(groups)):
     j=np.argmin([np.min(abs((v[g]-v[i])@axis)) for g in groups]);groups[j]=np.append(groups[j],i)
    assert np.array_equal(np.unique(np.concatenate(groups)),np.where(own)[0])
    pairs=list(b.shape_collision_filter_pairs)
    for j,g in enumerate(groups):
     hull=trimesh.convex.convex_hull(v[g]);mesh=newton.Mesh(vertices=np.asarray(hull.vertices,np.float32),indices=np.asarray(hull.faces,np.int32).ravel())
     if j==0:b.shape_source[src]=mesh
     else:
      t=b.add_shape_mesh(self.body_names.index(name),mesh=mesh,cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=.8,ke=20000.,kd=100.,gap=.0008),label=f'rigid_skin/{name}_part{j}')
      for a,c in pairs:
       if src in (a,c):b.shape_collision_filter_pairs.append(tuple(sorted((t,c if a==src else a))))
   np.savez(out/f'local{k}.npz',**{f'g{i}':v[g]*1000 for i,g in enumerate(groups)})
   scene_builder(b)
  return orig(self,iterations,indent,gravity,scene)
 with patch.object(env.PrototypeHand,'_build',wrap):
  return env.MineralV3Multi5GPUEnv('pebble07',num_envs=2)
def main():
 models=[];stats=[]
 for k in range(1,6):
  e=build(k);m=e.solver.mj_model;d=mj.MjData(m);m.jnt_range[[7,12,17,22]]=0
  fields='body_mass body_inertia body_ipos body_pos body_quat jnt_axis jnt_pos jnt_range exclude_signature'.split()
  if k==1:base={x:getattr(m,x).copy() for x in fields}
  for x in fields:assert np.allclose(base[x],getattr(m,x),atol=1e-9,rtol=1e-7),x
  assert sum(m.geom_bodyid==31)==k
  models.append((m,d))
  print('built',k,m.ngeom,flush=True)
  z=np.zeros((4096,3))
  for i,q in enumerate(qs):
   d.qpos[:32]=q;mj.mj_fwdPosition(m,d)
   for g,x in zip(d.contact.geom[d.contact.dist<0],d.contact.dist[d.contact.dist<0]):
    a,b=sorted(m.geom_bodyid[g])
    if a and b<=34:
     z[i,0]=max(z[i,0],-1000*x)
     if (a,b)==(11,31):z[i,1]=max(z[i,1],-1000*x)
     if 31 in (a,b):z[i,2]=max(z[i,2],-1000*x)
  if k==1:assert np.max(abs(ref['z'].max((1,2))-z[:,0]))<1e-6
  np.save(out/f'depth{k}.npy',z)
  print('counts',k,(z>.8).sum(0),z[590],flush=True)
 times=np.zeros((5,5))
 for r in range(5):
  for j in np.roll(np.arange(5),r):
   m,d=models[j];t=time.perf_counter()
   for q in qs:d.qpos[:32]=q;mj.mj_fwdPosition(m,d)
   times[j,r]=time.perf_counter()-t
 np.save(out/'times.npy',times);print(times)
if __name__=='__main__':main()

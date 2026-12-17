from morphlab.p0 import *
import mujoco as mj, env_multi9_gpu as env
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import trimesh
out=Path('results/morphlab')
e=MineralV3Multi5GPUEnv('pebble07',num_envs=2)
_,h,_=env._build_template('pebble07')
m=e.solver.mj_model;d=mj.MjData(m)
s=h.skin_arrays
from ax50_hand_vnext.visual import PrototypeVisualSkin
skin=PrototypeVisualSkin('left',e.body_names_single,rest_vertices=h.skin_rest_vertices)
owner=s['bone_indices'][np.arange(len(s['vertices'])),s['weights'].argmax(1)]
def fk(q):
 d.qpos[:32]=q;mj.mj_fwdPosition(m,d)
def depth():
 return max([0]+[-1000*c.dist for c in d.contact if c.dist<0 and min(c.geom)>=6 and max(c.geom)<25])
def crosses(A,B):
 ca=A.mean(1);cb=B.mean(1)
 ra=np.linalg.norm(A-ca[:,None],axis=2).max(1);rb=np.linalg.norm(B-cb[:,None],axis=2).max(1)
 l=cKDTree(ca).query_ball_tree(cKDTree(cb),ra.max()+rb.max());i=np.repeat(np.arange(len(l)),list(map(len,l)));j=np.concatenate(l).astype(int)
 ok=np.linalg.norm(ca[i]-cb[j],axis=1)<ra[i]+rb[j];i=i[ok];j=j[ok]
 def cut(x,y):
  a,b,c=y.transpose(1,0,2);n=np.cross(b-a,c-a);dots=lambda v,w:(v*w).sum(-1)
  for k in range(3):
   p=x[:,k];v=x[:,(k+1)%3]-p;t=dots(n,a-p)/(dots(n,v)+1e-30);r=p+t[:,None]*v
   yield (t>0)&(t<1)&(dots(n,np.cross(b-a,r-a))>0)&(dots(n,np.cross(c-b,r-b))>0)&(dots(n,np.cross(a-c,r-c))>0)
 return int(np.logical_or.reduce([*cut(A[i],B[j]),*cut(B[j],A[i])]).sum())
q0=np.zeros(32);fk(q0)
print('axis',d.xanchor[28],d.xaxis[28],d.xanchor[26],flush=True)
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,q,title in zip(axs,[q0,q0+np.eye(32)[28]*np.deg2rad(52),np.load(out/'audit.npz')['q'][590]],['Neutral','Thumb axial +52 deg','Sample #590']):
 fk(q)
 v,f=skin.update(np.c_[d.xpos[1:],R.from_matrix(d.xmat[1:].reshape(-1,3,3)).as_quat()]);v=v.astype(float)*1000;f=f.reshape(-1,3)
 meshes=[];ts=[]
 for g,name in [(7,'link_2_1'),(22,'link_1_0')]:
  k=m.geom_dataid[g];a=m.mesh_vertadr[k];x=(m.mesh_vert[a:a+m.mesh_vertnum[k]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])*1000
  meshes.append(trimesh.convex.convex_hull(x))
  ids=f[(owner[f]==list(s['bone_names']).index(name)).all(1)];ts.append(v[ids])
 c=min((c for c in d.contact if set(c.geom)=={7,22}),key=lambda c:c.dist,default=None)
 center=c.pos*1000 if c is not None and c.dist<0 else (meshes[0].centroid+meshes[1].centroid)/2
 u=meshes[0].centroid-meshes[1].centroid;u/=np.linalg.norm(u);n=np.cross(u,d.xaxis[28]);n/=np.linalg.norm(n);proj=np.stack([u,np.cross(n,u)],1)
 dep=max(0,-c.dist*1000) if c else 0
 print(title,'depth',dep,'cross',crosses(*ts),'axisDist',np.linalg.norm(np.cross(meshes[1].centroid-d.xanchor[28]*1000,d.xaxis[28])),flush=True)
 for obj,color,style,label in zip([*meshes,trimesh.Trimesh(v,f,process=False)],['teal','orangered','#18253e'],['--','--','-'],['Index hull','Thumb hull','Display skin']):
  lines=trimesh.intersections.mesh_plane(obj,n,center)
  ax.add_collection(LineCollection((lines-center)@proj,colors=color,linestyles=style,label=label))
 ax.set(xlim=(-28,28),ylim=(-25,25),aspect='equal',title=f'{title} | {dep:.2f} mm',xlabel='Local section (mm)')
axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'sections.png',dpi=135)
q=np.load(out/'audit.npz')['q']
for mode in ('same','reverse','random'):
 t=q.copy();order=np.argsort(q[:,8]);src=np.argsort(q[:,26])
 if mode=='reverse':src=src[::-1]
 if mode=='random':src=np.random.default_rng(1214).permutation(src)
 t[order,26:]=q[src,26:]
 y=[]
 for x in t:fk(x);y.append(depth())
 print(mode,np.sum(np.array(y)>.8),flush=True)

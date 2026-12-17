from scipy.spatial.transform import Rotation as R
from morphlab.split import *
from scipy.spatial import cKDTree
import matplotlib.pyplot as p
fig,axes=p.subplots(2,5,figsize=(15,6))
for k in range(1,6):
 e=build(k);m=e.solver.mj_model;d=mj.MjData(m);d.qpos[:32]=qs[590];mj.mj_fwdPosition(m,d)
 groups=np.load(out/f'local{k}.npz')
 for j,g in enumerate(np.where(m.geom_bodyid==31)[0]):
  l=m.geom_dataid[g];a=m.mesh_vertadr[l];v=(m.mesh_vert[a:a+m.mesh_vertnum[l]]@R.from_quat(np.roll(m.geom_quat[g],-1)).as_matrix().T+m.geom_pos[g])*1000
  origv=groups[f'g{j}'];hv=origv[ConvexHull(origv).vertices]
  print('check',k,j,len(v),len(hv),cKDTree(v).query(hv)[0].max(),cKDTree(hv).query(v)[0].max(),flush=True)
 if k==1:
  x=groups['g0'];center=x.mean(0);basis=np.linalg.svd(x-center,full_matrices=False)[2].T
  if np.linalg.det(basis)<0:basis[:,2]*=-1
 for row in range(2):
  ax=axes[row,k-1]
  for j,g in enumerate(groups.values()):
   pts=((g-center)@basis)[:,[0,row+1]];poly=pts[ConvexHull(pts).vertices];col=['#147a83','#f18c35','#6458a5','#ce4862','#7c9936'][j];ax.fill(*poly.T,fc=col+'33',ec=col,lw=1.5)
  ax.axis('equal');ax.axis('off');ax.set_title(f'{k} hulls' if k>1 else 'Original hull')
fig.suptitle('Mineral V3   /   Thumb metacarpal   |   two orthogonal projections',fontsize=16);fig.tight_layout();fig.savefig(out/'parts.png')

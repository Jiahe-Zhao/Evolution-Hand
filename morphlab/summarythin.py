from pathlib import Path
import numpy as np, trimesh, matplotlib.pyplot as plt,csv
from scipy.spatial import ConvexHull
o=Path('results/morphlab');rows=[]
fig,axs=plt.subplots(1,3,figsize=(13,4))
for k in range(5):
 a=np.load(o/f'rt{k}.npy');x=a[:,2:].reshape(-1,4,8);v=(a[:,0]<=.8)[:,None]&(x[:,:,0]>=2)&(x[:,:,1:5]>0).all(2)
 close=v&(x[:,:,0]<=30)
 g=np.load(o/f'ridge{k}.npy')
 h=ConvexHull(g);mesh=trimesh.convex.convex_hull(g)
 if not k:
  old=a;ok=close
  n=np.array([-.8,-.25,.48]);n/=np.linalg.norm(n)
  sphere=g[np.argmax(g@n)]+30*n
  assert np.allclose(a[:,0],np.load(o/'audit.npz')['z'].max((1,2)))
 sep=trimesh.proximity.closest_point_naive(mesh,sphere[None])[1][0]-30
 wall=-(h.equations[:,2,None]*np.arange(5,41)+h.equations[:,3,None]).max()
 row=[k,(a[:,0]>.8).sum(),(a[:,1]>.8).sum(),a[590,1],close.sum(),(ok&~close).sum(),len(np.unique(np.floor(x[close][:,5:]/5),axis=0)),x[:,:,0][v].max(),sep,wall]
 print(*row,flush=True);rows.append(row)
 if k in (0,2,4):
  z=g[:,[2,0]];u=ConvexHull(z).vertices;axs[0].plot(*z[np.r_[u,u[0]]].T,label=f'{k} mm')
axs[0].legend();axs[0].axis('equal');axs[0].set_title('Thumb root hull | projection (mm)')
r=np.array(rows)
for j,l,title in [(1,1,'Self-penetration >0.8 mm (%)'),(2,3,'Pose #590 | web depth (mm)')]:
 y=r[:,l]/(40.96 if j==1 else 1);axs[j].plot(range(5),y,'o-',color='teal');axs[j].set(title=title,xlabel='Local reduction (mm)',xticks=range(5))
for ax in axs:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(o/'thin.png',dpi=110)
np.savetxt(o/'thin.csv',r,delimiter=',',fmt='%.6f',header='mm,invalid,pair,depth590,close,lost,vox,span,sphereGap,axisClearance')

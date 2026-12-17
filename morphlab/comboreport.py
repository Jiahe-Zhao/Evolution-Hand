import numpy as np,trimesh,mujoco as mj,csv
from pathlib import Path
import matplotlib.pyplot as plt
o=Path('results/morphlab');rows=[]
m=mj.MjModel.from_binary_path(str(o/'ridge0.mjb'));d=mj.MjData(m);mj.mj_fwdPosition(m,d)
axis=d.xmat[8].reshape(3,3)[:,0]@d.xmat[31].reshape(3,3)
for k in [0,2,3]:
 for offset in [0,-2,-4]:
  g=np.load(o/f'ridge{k}.npy')+offset*axis
  a=np.load(o/f'combo{k}_{offset}.npy');x=a[:,2:].reshape(-1,4,8)
  ok=a[:,0]<=.8
  v=ok[:,None]&(x[:,:,0]>=2)&(x[:,:,1:5]>0).all(2);c=v&(x[:,:,0]<=30)
  if not k and not offset:
   base=c;orig=ok;n=np.array([-.8,-.25,.48]);n/=np.linalg.norm(n);center=g[np.argmax(g@n)]+30*n
   assert np.allclose(a[:,0],np.load(o/'audit.npz')['z'].max((1,2)))
  gap=trimesh.proximity.closest_point_naive(trimesh.convex.convex_hull(g),center[None])[1][0]-30
  rows.append([k,offset,(~ok).sum(),100*(~ok).mean(),(a[:,1]>.8).sum(),a[590,1],c.sum(),(base&~c).sum(),len(np.unique(np.floor(x[c][:,5:]/5),axis=0)),x[:,:,0][v].max(),gap,(ok&~orig).sum(),(~ok&orig).sum()])
with open(o/'combo.csv','w') as f:
 w=csv.writer(f);w.writerow('thin_mm X_mm fails pct web_count pose590_mm candidates lost voxels span_mm sphereGap_mm recovered new_fail'.split());w.writerows(rows)
fig,axs=plt.subplots(1,3,figsize=(11,4))
for ax,i,l,col in zip(axs,[3,6,10],['Self penetration (%)','Near-opposition pairs','60 mm sphere gap (mm)'],['Oranges','GnBu','Purples']):
 y=np.array(rows)[:,i].reshape(3,3);ax.imshow(y,cmap=col,vmin=y.min()-.3*np.ptp(y),vmax=y.max()+.3*np.ptp(y))
 for (r,c),value in np.ndenumerate(y):ax.text(c,r,f'{value:.2f}' if i!=6 else str(int(value)),ha='center',va='center',fontsize=14,color='white' if value>y.mean() else '#122134')
 ax.set(xticks=range(3),yticks=range(3),xticklabels=[0,-2,-4],yticklabels=[0,2,3],xlabel='Base X (mm)',ylabel='Thinning (mm)',title=l)
fig.tight_layout();fig.savefig(o/'combo.png',dpi=120)

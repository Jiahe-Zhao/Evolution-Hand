import numpy as np,csv
from pathlib import Path
out=Path('results/morphlab')
rows=[]
for path in sorted((out/'mount').glob('*.npz')):
 a=np.load(path);p,n,z=a['p'],a['n'],a['z']
 delta=p[:,1:]-p[:,:1];dist=np.linalg.norm(delta,axis=2);v=delta/dist[:,:,None]
 c=np.minimum((v*n[:,:1]).sum(2),-(v*n[:,1:]).sum(2))
 mid=(p[:,1:]+p[:,:1])/2
 good=(z[:,None]<=.8)&((n[:,1:]*n[:,:1]).sum(2)<=-.5)
 row=[path.stem,(z>.8).sum(),round(100*(z>.8).mean(),3)]
 for ang in [45,55,65]:
  valid=good&(c>=np.cos(np.deg2rad(ang)))
  close=valid&(dist>=2)&(dist<=30)
  vox=np.unique(np.floor(mid[close]/5),axis=0)
  row.extend([len(vox),close.any(1).sum(),round(dist[valid].max(initial=0),2)])
  if ang==55:row.extend(close.sum(0).tolist()+[round(dist[valid[:,0],0].max(initial=0),2)])
 rows.append(row);print(*row)
with open(out/'mount.csv','w') as f:
 w=csv.writer(f);w.writerow('case count pct vox45 hits45 span45 vox55 hits55 span55 index middle ring little ixspan vox65 hits65 span65'.split());w.writerows(rows)

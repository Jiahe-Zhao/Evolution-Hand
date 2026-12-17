from pathlib import Path
import csv,numpy as np
from scipy.stats import rankdata
root=Path('results/inhand/budget');rows=[]
for r in csv.DictReader(open(root/'byhand.csv')):
 if r['status']!='verified':continue
 a=np.load(root/(r['name']+'.npy'));F=a[:,32:51];zones=np.stack([F[:,4*l+1:4*l+4].sum(1) for l in range(4)]+[F[:,16:].sum(1),F[:,[0,4,8,12]].sum(1)],1)
 t=int(((zones>.01).sum(1)<2).sum());r.update(under_two_ms=t,under_two_pct=t*100/len(a));rows.append(r)
with open('results/inhand/shape/support.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def v(k):return rankdata([float(r[k]) for r in rows])
c=np.stack([np.ones(35),v('tilt')],1);m=np.eye(35)-c@np.linalg.pinv(c)
for k in 'thumb fingers width radius ratio mount angle lateral'.split():print(k,round(np.corrcoef(m@v(k),m@v('under_two_pct'))[0,1],3))

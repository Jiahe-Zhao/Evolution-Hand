from pathlib import Path
import numpy as np,json,csv,sys
from scipy.spatial.distance import cdist
root=Path('results/'+sys.argv[1]);n=int(sys.argv[2])
records=[];pool=[];metrics=[]
for i in range(n):
 p=root/f'S{i:03}';r=json.loads((p/'status.json').read_text());v=r.pop('g')
 r.update(zip('thumb fingers width radius ratio mount angle lateral'.split(),v))
 if r['status']=='generated':
  r.update(json.loads((p/'check.json').read_text()))
  if r['legal']:
   pool.append(i);metrics.append(v)
   r['status']='pass'
  else:r['status']='neutral' if r['neutral']>.8 else 'binding/inertia'
 records.append(r)
from collections import Counter
print(Counter(r['status'].split(':')[0] for r in records))
print(Counter(r.get('pair') for r in records if r['status']=='neutral'))
print([sum(records[j][k]<=.8 for j in pool) for k in ['spread','curl','opp']])
print('all',sum(max(records[j][k] for k in ['spread','curl','opp'])<=.8 for j in pool))
for k in ['angle','width','mount','ratio']:
 print(k,[(len(t),sum(r['status']=='pass' for r in t)) for t in np.array_split(sorted(records,key=lambda x:x[k]),4)])
if n==128:
 X=np.array(metrics)/[.55,.55,.55,.5,.4,20,50,30]
 D=cdist(X,X);sel=list(np.unravel_index(D.argmax(),D.shape))
 while len(sel)<16:sel.append(D[sel].min(0).argmax())
 chosen=[pool[i] for i in sel];print(chosen);(root/'chosen.json').write_text(json.dumps(chosen))
 for r in records:r['video']=int(r['id'] in chosen)
with (root/'results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)));w.writeheader();w.writerows(records)

import csv,json,sys,numpy as np
from pathlib import Path
def read(p):return list(csv.DictReader(open(str(p)+'.csv')))
def write(p,rows):
 with open(p+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def verify(tag):
 a={t:read(tag+'/'+t) for t in ['opp','pinch','wrap','ind','force','inhand','load']}
 ns=sorted({r['name'] for r in a['opp']});assert len(ns)==({'B':2,'I':1}.get(tag,5))
 results=[]
 for n in ns:
  b={t:[r for r in a[t] if r['name']==n] for t in a}
  for t,k,idx in [('opp',168,['task','trial','delay']),('pinch',48,['mode','trial']),('wrap',54,['shape','mm','trial']),('ind',3,['task']),('force',3,['task']),('inhand',180,['diam','k','i'])]:
   assert len(b[t])==len(set(tuple(r[i] for i in idx) for r in b[t]))==k
  s={t:sum(int(r['passed']) for r in b[t]) for t in a if t!='load'}
  def items(t):return {(r['shape'],r['mm']) for r in b[t] if r.get('passed','1')=='1'}
  eligible=items('wrap')
  assert items('load')==eligible and len(b['load'])==8*len(eligible)
  tasks=[['weight'],['shear+','shear-'],['twist+','twist-'],['offset+','offset-']]
  load=0;stable=0
  for h,d in eligible:
   z={r['mode']:r['reason']=='ok' for r in b['load'] if (r['shape'],r['mm'])==(h,d)}
   assert len(z)==8
   if z['control']:load+=sum(all(z[k] for k in m) for m in tasks);stable+=1
  groups=[s['opp']/168,s['pinch']/48,s['wrap']/54,load/24,s['inhand']/180,s['ind']/3,s['force']/3]
  inside=sum(int(r['inside']) for r in b['inhand'])
  r=dict(name=n,**s,eligible=len(eligible),stable=stable,load=load,inside=inside,macro=np.mean(groups),seen=np.mean(np.array(groups)[[1,2,5]]),transfer=np.mean(np.array(groups)[[0,3,4,6]]))
  results.append(r)
  print(n,*[r[t] for t in ['opp','pinch','wrap','load','inside','inhand','ind','force']],round(r['macro'],4))
 return results
if __name__=='__main__':
 results=[r for t in sys.argv[1] for r in verify(t)]
 write('heldout',results)

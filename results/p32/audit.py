from report import *
from pathlib import Path
for f in ('main','fresh'):
 rows=read(f);print(f,len(rows))
 for t in ts:
  w=[r for r in rows if r['test']=='base' and r['passed']=='1' and int(r['t'])==t]
  print(t,'balance p95',np.percentile([abs(1-float(r['support'])) for r in w],95),'dual',sum(r['dual']=='1' for r in w))
  for r in w:
   assert (r['wrap']=='1')==(float(r['wrap_ms'])>=90)
   assert (r['palm']=='1')==(float(r['palm_ms'])>=90)
   if t==6:assert (r['dual']=='1')==(float(r['dual_ms'])>=90)
   else:assert r['dual']==''
   assert float(r['work_mJ'])<=float(r['total_mJ'])+1e-9
  for k in ['X+','X-','Y+','Y-','T+','T-','load15','load20','still']:
   a=[r for r in rows if r['test']==k and int(r['t'])==t and r['passed']=='1']
   assert np.median([abs(float(r['support'])-1) for r in a])<.02
case=read('case');assert len(case)==10 and all(r['passed']=='1' for r in case)
print('case twist',[(r['test'],r['delta_deg']) for r in case[-2:]])
print('pass')

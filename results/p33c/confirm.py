from common import *
import tarfile,hashlib
with tarfile.open('models.tar.gz') as f:
 a=json.load(f.extractfile('selected.json'));assert len(a)==36
 for z in a:
  assert hashlib.sha256(f.extractfile(z['name']+'.xml').read()).hexdigest()==z['sha256']
  assert {k:v for k,v in z.items() if k!='sha256'} in rows(z['rep'],8)
print('verified',len(a),'selections',len(set(z['name'] for z in a)),'distinct')
details=read('pairs')
D=read('comparison')
for v in D:
 q=[z for z in details if not v['t'] or z['t']==v['t']]
 if v['metric'] in ['total_mJ','slip']:continue
 assert np.isclose((int(v['E'])-int(v['R']))*100/v['N'],v['delta'])
 if v['metric']=='all9':
  assert int(v['E'])==sum(z['E9'] for z in q) and int(v['R'])==sum(z['R9'] for z in q)
b=read('lineage');h=read('recalls')
assert len(h)==180 and len(b)==36
assert len(read('leaders'))==216
assert len(read('reliability'))==72
for s in 'ER':
 q=[z for z in b if z['side']==s]
 print(s,Counter(z['born'] for z in q),sum(z['recalled']>0 for z in q))
 assert sum(v['new'] for v in read('budget') if v['side']==s)==432
print('reference replays',len(read('replay')))

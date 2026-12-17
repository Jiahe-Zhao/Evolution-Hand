from audit import *
from collections import Counter
import p3pick as p
p.out=Path('.')
def integrity():
 for t in 'GR':
  pool=[]
  for j in range(1,21):
   a=p.archive(t,j);assert len(a)==64*j
   assert len(set(tuple(np.round(x['g'],8)) for x in a))==len(a)
   if j==1:pool=[x['id'] for x in a]
   if j>1 and t=='G':
    sel=Path(f'survivors{j:02d}.txt').read_text().splitlines()
    assert len(set(sel))==64 and set(sel)<=set(pool+[x['id'] for x in a[-64:]])
    pool=sel
  print(t,'ineligible',Counter(x.get('reason') for x in a))
  robust=json.load(open(t+'robust.json'))
  assert len(robust)==12
  print(t,'secondary',np.round(np.mean([r['testQuality'] for r in robust]),4),max(r['testQuality'] for r in robust))
  for r in json.load(open(t+'pick.json')):
   assert r['g']==next(x for x in a if x['id']==r['id'])['g']
   rep=json.load(open('models/'+r['name']+'/report.json'))
   assert rep['pen_mm']<=.8 and rep['gpu_steps']==5 and list(rep['genome'].values())==r['g']
  print('survivor/initial genes',np.round(np.median([x['g'] for x in a if x['id'] in pool],0),4))
 for f in ['calibrate','confirm']:
  rows=json.load(open(f+'.json'));assert len(rows)==(12 if f=='calibrate' else 10)
  print(f,max(r['diffmm'] for r in rows))
  for t,v in [('pin','exactP'),('wrap','exactW'),('ind','exactI')]:
   print(t,sum((u=='ok')!=(w=='ok') if t!='ind' else u!=w for r in rows for u,w in zip(r[t],r[v])))
if __name__=='__main__':
 p.report();integrity()
 rows=[r for t in 'BIGR' for r in verify(t)]
 write('heldout',rows)
 for t in 'GR':
  a=[r for r in rows if r['name'].startswith('P3'+t)]
  print(t,'macro/seen/transfer',np.mean([[r['macro'],r['seen'],r['transfer']] for r in a],0))
  print('totals',np.sum([[r[k] for k in 'opp pinch wrap load inhand ind force'.split()] for r in a],0))
  print('best',max(a,key=lambda r:r['macro'])['name'])

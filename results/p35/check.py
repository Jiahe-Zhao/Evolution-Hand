from common import *
from pathlib import Path
from math import sqrt
keys='thumb fingers width radius ratio mount_mm angle_deg lateral_deg'.split()
span=np.array([.34,.32,.16,.23,.20,12,30,19])
def genes(v):return np.array([v[j] for j in keys])
def audit(final=False):
 B=[];F=[];N=0;locks=[];banks=[];hands={};alloc=Counter()
 for r in R:
  for k in range(9):
   if not Path(f's{r}_{k}.json').exists():
    assert not final;continue
   tag=f's{r}_{k}';bank=35100+r*10+k
   O=json.load(open(f'{bank}.json'));banks+=O
   assert len(O)==[16,16,16,16,16,16,16,48,128][k]
   assert all(o['seed']==bank and o['i']==i//4 for i,o in enumerate(O))
   a=rows(r,k);b=raw(r,k);N+=len(b);by=defaultdict(list)
   for z in b:
    assert len(z['mask'])==9 and z['all9']==int(z['mask']=='111111111')<=z['stable']<=z['valid']
    by[z['side'],z['name']].append(z)
   assert len(by)==len(a)
   if k==8:
    lock=json.load(open(f'lock{r}.json'));locks+=lock
    assert [v['name'] for v in lock]==[v['name'] for v in a]

   for s in ('I' if not k else 'ABD'):
    for t in T:
     g=[v for v in a if v['side']==s and v['t']==t]
     assert len(g)==(12 if not k else 4 if k<7 else 3 if k==7 else 1)
     if 0<k<7:assert sum(v['born']==k for v in g)==len(g)-2
     if k==8:assert win([v for v in rows(r,7) if v['side']==s and v['t']==t])['name']==g[0]['name']
     ids={v['name']:range(len(O)//4) for v in g}
     for v in g:
      name=v['name'];z=by[s,name]
      if name not in hands:assert v['born']==k;hands[name]=v
      assert np.array_equal(genes(v),genes(hands[name]))
      assert len(z)==v['N'] and sorted((u['h'],u['i']) for u in z)==sorted((o['shape'],o['i']) for o in O if o['i'] in ids[name])
      assert all(sum(u[i] for u in z)==v[i] for i in ['all9','stable','valid','load','push','twist'])
      if 0<k<7:alloc[s,v['N']]+=1
     n=sum(v['N'] for v in g);assert n==(192 if not k else 64 if k<=6 else 144 if k==7 else 128)
     B.append(dict(rep=r,k=k,t=t,side=s,n=n))
 if final:
  assert len(hands)==1440 and len(banks)==2880 and N==64800 and len(locks)==90
  assert len({tuple(o['pos']+[o['mu'],o['mass']]) for o in banks})==len(banks)
  for r,s,t in itertools.product(R,'ABD',T):
   assert sum(v['n'] for v in B if v['rep']==r and v['side'] in ('I',s) and v['t']==t)==848
   a=[v for v in hands.values() if v['rep']==r and v['side'] in ('I',s) and v['t']==t]
   assert len({tuple(genes(v)) for v in a})==24
  put('budget',B)
 print('hands',len(hands),'conditions',len(banks),'trials',N,'slots',len(locks),alloc)
if __name__=='__main__':
 import sys
 audit('full' in sys.argv)

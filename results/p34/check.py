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
   tag=f's{r}_{k}';bank=34100+r*10+k
   O=json.load(open(f'{bank}.json'));banks+=O
   assert len(O)==[16,24,24,24,24,24,24,48,128][k]
   assert all(o['seed']==bank and o['i']==i//4 for i,o in enumerate(O))
   a=rows(r,k);b=raw(r,k);N+=len(b);by=defaultdict(list)
   for z in b:
    assert len(z['mask'])==9 and z['all9']==int(z['mask']=='111111111')<=z['stable']<=z['valid']
    by[z['side'],z['name']].append(z)
   assert len(by)==len(a)
   if k==8:
    lock=json.load(open(f'lock{r}.json'));locks+=lock
    assert [v['name'] for v in lock]==[v['name'] for v in a]
   if 0<k<7:l=read(tag+'alloc');assert len(l)==24
   for s in ('I' if not k else 'ABCD'):
    for t in T:
     g=[v for v in a if v['side']==s and v['t']==t]
     assert len(g)==(12 if not k else (4 if s in 'AB' else 6) if k<7 else 3 if k==7 else 1)
     if 0<k<7:assert sum(v['born']==k for v in g)==len(g)-2
     if k==8:assert win([v for v in rows(r,7) if v['side']==s and v['t']==t])['name']==g[0]['name']
     ids={v['name']:list(range(2 if s in 'CD' and k<7 else v['N']//4)) for v in g}
     if s in 'CD' and k<7:
      for j,p in enumerate(z for z in l if z['side']==s and z['t']==t):
       ranked=[]
       for v in g:
        name=v['name'];n=4*len(ids[name]);x=sum(z['all9'] for z in by[s,name] if z['i'] in ids[name])
        ranked.append(((x+.5)/(n+1),sqrt(x*(1-x/n)+.25)/(n+1),n,name))
       ranked.sort(key=lambda q:-q[0]);c=(ranked[1][0]+ranked[2][0])/2
       q=max(ranked,key=lambda q:(round(q[1]-abs(q[0]-c),11),round(q[1],11),-q[2],q[3]))
       name=p['name'];actual=next(v for v in ranked if v[3]==name)
       assert abs(actual[1]-abs(actual[0]-c)-(q[1]-abs(q[0]-c)))<1e-10 and actual[2]==p['n'] and abs(p['boundary']-c)<1e-10
       ids[name].append(j+2)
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
  assert len(hands)==2520 and len(banks)==3360 and N==84480 and len(locks)==120
  assert len({tuple(o['pos']+[o['mu'],o['mass']]) for o in banks})==len(banks)
  for r,s,t in itertools.product(R,'ABCD',T):
   assert sum(v['n'] for v in B if v['rep']==r and v['side'] in ('I',s) and v['t']==t)==848
   a=[v for v in hands.values() if v['rep']==r and v['side'] in ('I',s) and v['t']==t]
   assert len({tuple(genes(v)) for v in a})==(24 if s in 'AB' else 36)
  put('budget',B)
 print('hands',len(hands),'conditions',len(banks),'trials',N,'slots',len(locks),alloc)
if __name__=='__main__':
 import sys
 audit('full' in sys.argv)

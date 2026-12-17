from common import *
def audit(full=False):
 seen=set();hands=set();reject=[];ledger=[];n=0;recalls=[];lineage=[];training=[]
 for r in R:
  mem=defaultdict(list);prev={}
  for k in range(9):
   if not Path(f's{r}_{k}.json').exists():
    assert not full
    break
   a=rows(r,k);b=raw(r,k);n+=len(b);reject+=json.load(open(f's{r}_{k}.json'))['fail']
   size=16 if k<7 else 48 if k==7 else 128
   bank=33700+10*r+k;obj=json.load(open(f'{bank}.json'))
   assert len(obj)==size and len({q['shape'] for q in obj})==4
   assert all(o['seed']==bank for o in obj)
   cond={(o['shape'],o['i']) for o in obj};assert len(cond)==size
   for o in obj:
    z=(o['shape'],*o['pos'],o['mass'],o['mu']);assert z not in seen;seen.add(z)
   D=defaultdict(list)
   for x in b:
    mask=list(map(int,x['mask']))
    assert len(mask)==9 and x['all9']==min(mask) and max(mask)<=x['stable'] and min(mask[3:7])==x['push'] and min(mask[7:])==x['twist'] and mask[2]==x['load']
    if x['stable']:assert x['depth']<=.8 and x['slip']<=10
    D[x['side'],x['name']].append(x)
    for s in ('ER' if not k else x['side']):mem[s,x['name']].append(x)
   assert len(b)==len(a)*size and len(D)==len(a)
   for v in a:
    q=D[v['side'],v['name']];assert len(q)==size and {(j['h'],j['i']) for j in q}==cond
    assert all(v[m]==sum(j[m] for j in q) for m in ['valid','stable','all9','push','twist','load'])
   arcrows=arc(r,k) if k<7 and Path(f'archive{r}_{k}.csv').exists() else []
   if full and k<7:assert arcrows
   for t in T:
    for s in 'ER':
     g=[v for v in a if v['t']==t and v['side']==(s if k else 'I')]
     assert len(g)==(12 if not k else 4 if k<=6 else 3 if k==7 else 1)
     new=[v for v in g if v['born']==k];assert len(new)==(12 if not k else 2 if k<=6 else 0)
     hands.update(v['name'] for v in new)
     if k:
      parents=prev[t,s]
      assert {q['name'] for q in g if q['born']!=k}==set(parents)
      for v in new:
       if s=='E':assert {v['a'],v['b']}==set(parents)
       else:assert v['a']==v['b']==''
      if 1<=k<=6:
       for v in g:
        p=parents.get(v['name'])
        training.append(dict(rep=r,t=t,stage=k,side=s,name=v['name'],role=p['role'] if p else 'new',born=v['born'],last=p['last'] if p else k,all9=v['all9'],stable=v['stable']))
     if arcrows:
      A=[v for v in arcrows if v['side']==s and v['t']==t]
      assert len(A)==12+2*k
      for h in A:
       hist=mem[s,h['name']]
       assert len(hist)==h['trials'] and sum(z['all9'] for z in hist)==h['success'] and sum(z['stable'] for z in hist)==h['held']
      prev[t,s]={v['name']:v for v in A if v['role']!='reserve'}
      assert len(prev[t,s])==(2 if k<6 else 3)
      if 0<k<6:
       q=next(v for v in A if v['role']=='recall');assert q['last']<k;recalls.append(q)
     elif k==7:
      q=win(g);prev[t,s]={q['name']:q}
      lineage.append(dict(rep=r,t=t,side=s,name=q['name'],born=q['born'],n_train=len(mem[s,q['name']])-48,validation=q['all9']))
     elif k==8:
      locked=json.load(open(f'lock{r}.json'));assert any(v['name']==g[0]['name'] and v['side']==s for v in locked)
     ledger.append(dict(rep=r,t=t,side=s,stage=k,candidates=len(g),new=len(new),trials=size*len(g),stable=sum(v['stable'] for v in g),all9=sum(v['all9'] for v in g)))
 put('budget',ledger)
 if training:put('training',training)
 if lineage:put('lineage',lineage)
 print('hands',len(hands),'eval',n,'conditions',len(seen),'recalls',len(recalls),'failed',Counter(q[0][2] for q in reject))
 if full:
  assert len(hands)==648 and n==27072 and len(seen)==1728 and len(recalls)==180
  assert set(v['name'] for v in read('geometry'))==hands
  for r,t,s in itertools.product(R,T,'ER'):
   a=[z for z in ledger if z['rep']==r and z['t']==t and z['side']==s]
   assert sum(x['trials'] for x in a)==848 and sum(x['new'] for x in a)==24
  print('full audit passed')
if __name__=='__main__':
 import sys
 audit('full' in sys.argv)

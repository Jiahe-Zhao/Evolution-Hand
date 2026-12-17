import numpy as np, json,csv
from collections import Counter
from pathlib import Path
hs=['sphere','cylinder','box','rock']
def load(f):return list(csv.DictReader(open(f+'.csv')))
def wr(f,a):
 with open(f+'.csv','w') as c:
  w=csv.DictWriter(c,fieldnames=a[0]);w.writeheader();w.writerows(a)
def key(r):return hs.index(r['shape']),int(r['i'])
def read(files,seed,N):
 out={}
 for f in files:
  for r in load(f):
   assert int(r['seed'])==seed
   r['hold']=int(r['reason'] not in ('init','drop'))
   for s in ['ok','valid']:r[s]=int(r[s])
   if r['valid']:
    assert np.isfinite([float(r[x]) for x in ['slip','depth','work_mJ','peak_N']]).all()
    assert r['hold']==(float(r['slip'])<=10 and int(r['free_ms'])==500)
   if r['hold']:
    assert r['ok']==(float(r['depth'])<=.8 and float(r['thumb'])>.01 and float(r['count'])>=2 and float(r['angle'])>=100 and int(r['prox_ms'])>=90 and float(r['palm'])>=.05 and float(r['upMin'])>0 and float(r['up'])>=.05)
   out.setdefault((int(r['t']),r['mode'],r['res']),[]).append(r)
 for a in out.values():
  a.sort(key=key);assert [key(r) for r in a]==[(j,i) for j in range(4) for i in range(N)]
 return out
def ci(k,n):
 z=1.96;p=k/n;a=(p+z*z/(2*n))/(1+z*z/n);b=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
 return f'{max(0,a-b)*100:.2f}–{(a+b)*100:.2f}'
def med(a,k):return round(np.median([float(r[k]) for r in a]),3) if a else ''
def report():
 stages=[read(['pilot16','topo16'],2601,16),read(['main64','topo64'],2602,64),read(['main200','topo200'],2603,200),read(['rep5','rep46'],2604,80)]
 S=stages[2];assert all(len(g)==12 for g in stages);obj=sorted(json.load(open('2603.json')),key=key)
 totals=[];bins=[];pairs=[];local=[];fails=[]
 for G in stages:
  for (t,m,res),a in sorted(G.items()):
   for h in ['all']+hs:
    b=[r for r in a if h=='all' or h==r['shape']]
    v=[r for r in b if r['valid']];p=[r for r in v if r['ok']];w=[r for r in v if r['hold']]
    z=dict(seed=b[0]['seed'],t=t,mode=m,res=res,h=h,N=len(b),valid=len(v),hold=len(w),ok=len(p),ok95_pct=ci(len(p),len(b)) if G is not stages[3] else '',hold95_pct=ci(len(w),len(b)) if G is not stages[3] else '',peakN_valid=med(v,'peak_N'),slipMM_hold=med(w,'slip'),workMJ_hold=med(w,'work_mJ'),peakN_ok=med(p,'peak_N'),slipMM_ok=med(p,'slip'),workMJ_ok=med(p,'work_mJ'))
    totals.append(z)
    if G is S and h=='all':
     fails.append(dict(t=t,mode=m,res=res,**{k:sum(r['reason']==k for r in a) for k in 'init drop depth thumb digits wrap palm support ok'.split()}))
     if res=='equal':print(t,m,len(v),len(w),len(p),z['ok95_pct'],Counter(r['shape'] for r in p),z['peakN_valid'],z['slipMM_hold'],z['workMJ_hold'])
   if G is stages[3]:
    for metric in ['valid','hold','ok']:
     u=np.array([r[metric] for r in a]).reshape(-1,5).sum(1)
     local.append(dict(t=t,mode=m,res=res,metric=metric,**{'pass'+str(i):sum(u==i) for i in range(6)}))
   if G is not S:continue
   for k,L,U in [('mass',20,150),('mu',.4,1),('D',40,60),('x',-15,15),('z',-15,15),('height',-5,5)]:
    ed=np.linspace(L,U,5)
    for l,u in zip(ed,ed[1:]):
     b=[r for r,o in zip(a,obj) if l<=o[k]<u];bins.append(dict(t=t,mode=m,res=res,axis=k,lo=l,hi=u,N=len(b),**{j:sum(r[j] for r in b) for j in ['valid','hold','ok']}))
 rng=np.random.default_rng(2606)
 for res in ['equal','native']:
  for t,m,j,q in [(4,'B',5,'B'),(6,'B',5,'B'),(6,'B',4,'B')]+[(t,'B',t,'A') for t in (4,5,6)]:
   for k in ['valid','hold','ok']:
    a=S[t,m,res];b=S[j,q,res]
    diff=np.array([r[k]-s[k] for r,s in zip(a,b)]).reshape(4,200)
    boot=sum(rng.choice(d,(10000,200)).sum(1) for d in diff)/8
    lo,hi=np.percentile(boot,[2.5,97.5])
    pairs.append(dict(res=res,comparison=f'{t}{m}-{j}{q}',metric=k,gain=(diff>0).sum(),loss=(diff<0).sum(),delta_pp=diff.sum()/8,lo=lo,hi=hi))
 wr('summary',totals);wr('strata',bins);wr('paired',pairs);wr('repeat',local);wr('failure',fails)
 for res in ['equal','native']:
  print(res,[(r['t'],r['ok'],r['hold']) for r in totals if r['seed']=='2603' and r['res']==res and r['mode']=='B' and r['h']=='all'])
  a=[S[t,'B',res] for t in [4,5,6]];ix=[i for i in range(800) if all(b[i]['valid'] for b in a)]
  print('common',len(ix),[(sum(b[i]['hold'] for i in ix),sum(b[i]['ok'] for i in ix)) for b in a])
  print('extra',Counter((r['ok'],float(r['extra_ms'])>=90) for r in a[-1] if r['hold']))
if __name__=='__main__':report()

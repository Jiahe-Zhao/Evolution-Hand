import numpy as np,csv,json,statistics,itertools
from collections import defaultdict,Counter
from pathlib import Path
T=[4,5,6];R=range(1,7);S='ER';H=['sphere','cylinder','box','rock']
K='thumb fingers width radius ratio mount_mm angle_deg lateral_deg'.split()
def read(f):
 with open(f+'.csv') as fd:a=list(csv.DictReader(fd))
 for row in a:
  for k,v in row.items():
   if v and k not in ['name','a','b','side','h','mask','metric','family','arm','parameter','cohort','E','R','origin','shape']:row[k]=float(v)
 return a
def write(f,a):
 with open(f+'.csv','w') as fd:
  w=csv.DictWriter(fd,fieldnames=a[0]);w.writeheader();w.writerows(a)
def state(r,k):return json.load(open(f'state{r}_{k}.json'))
def get(r,k,raw=False):return read(f's{r}_{k}'+('raw' if raw else ''))
def audit():
 summary=[];names=set();seen=set();fails=[];total=0
 for r in R:
  for k in range(9):
   if not Path(f'state{r}_{k}.json').exists():continue
   a=get(r,k);b=get(r,k,True);sel=state(r,k)['sel'];fail=state(r,k)['fail'];fails.extend(fail)
   n=8 if k<7 else 32 if k==7 else 128
   bank=33500+10*r+k;obj=json.load(open(f'{bank}.json'));assert len(obj)==n
   assert Counter(o['shape'] for o in obj)=={h:n//4 for h in H}
   assert all(o['seed']==bank for o in obj)
   for o in obj:
    sig=(o['shape'],*o['pos'],o['D'],o['mu']);assert sig not in seen;seen.add(sig)
   assert len(sel)==(18 if k<7 else 6 if k==7 else 0)
   D=defaultdict(list)
   for z in b:
    D[z.get('side','I'),z['name']].append(z);m=list(map(int,z['mask']))
    assert len(m)==9 and all(v<=z['stable'] for v in m) and min(m)==z['all9'] and m[2]==z['load'] and min(m[3:7])==z['push'] and min(m[7:])==z['twist']
    if z['stable']:assert z['depth']<=.8 and z['slip']<=10
   total+=len(b);assert len(D)==len(a) and len(b)==n*len(a)
   for z in a:
    v=D[z.get('side','I'),z['name']]
    assert len(v)==n and {(q['h'],q['i']) for q in v}=={(o['shape'],o['i']) for o in obj}
    assert all(sum(q[m] for q in v)==z[m] for m in ['stable','all9','valid','push','load','twist'])
    if z['stable']:assert np.isclose(z['work'],np.median([q['total_mJ'] for q in v if q['stable']]))
   for t in T:
    for side in ('I' if not k else 'ERI' if k==8 else S):
     g=[v for v in a if v['t']==t and v.get('side','I')==side]
     assert len(g)==(30 if k==0 else 8 if k<=6 else 3 if k==7 else 1)
     fresh=[v for v in g if v['name'].startswith(f'U{r}{side}{k}_')]
     assert len(fresh)==(30 if not k else 5 if k<=6 else 0)
     if k and side!='I':
      parents={z['name'] for z in state(r,k-1)['sel'] if z['side']==side and z['t']==t}
      assert parents=={v['name'] for v in g if v not in fresh}
      if side=='E':assert all(v['a'] in parents and v['b'] in parents for v in fresh)
      else:assert all(not v['a'] for v in fresh)
     names.update(v['name'] for v in fresh)
     if k<8:
      for arm in (S if k==0 else side):
       chosen=[z for z in sel if z['t']==t and z['side']==arm]
       assert len(chosen)==(3 if k<7 else 1)
       assert {c['name'] for c in chosen}<={z['name'] for z in g}
       if k==7:assert chosen[0]['name']==max(g,key=lambda z:(z['all9'],z['stable'],-z['work'],-z['slip']))['name']
     summary.append(dict(rep=r,t=t,side=side,stage=k,N=len(g)*n,new=len(fresh),stable=np.mean([z['stable']/n for z in g]),all9=np.mean([z['all9']/n for z in g])))
 print('checks',total,'hands',len(names),'objects',len(seen),'rejects',Counter(z[1] for z in fails))
 write('budget',summary)
def feature():
 results=[]
 for stage in [0,7]:
  if not all(Path(f'state{r}_{stage}.json').exists() for r in R):continue
  for param in K+['relative']:
   for t in T+[0]:
    by=[];elite=[];other=[];corr=[]
    for r in R:
     rd=[];cr=[]
     for j in (T if t==0 else [t]):
      a=list({v['name']:v for v in get(r,stage) if v['t']==j}.values())
      x=np.array([v[param] if param!='relative' else v['thumb']/v['fingers'] for v in a]);y=np.array([v['all9'] for v in a])
      order=sorted(range(len(a)),key=lambda i:(-a[i]['all9'],-a[i]['stable'],a[i]['work'],a[i]['slip']))
      n=max(1,len(a)//3);e=x[order[:n]].mean();o=x[order[n:]].mean();elite.append(e);other.append(o);rd.append(e-o)
      if np.std(x)>0 and np.std(y)>0:cr.append(np.corrcoef(x,y)[0,1])
     by.append(np.mean(rd));corr+=cr
    results.append(dict(stage=stage,t=t,parameter=param,top=np.mean(elite),rest=np.mean(other),diff=np.mean(by),positive=sum(d>0 for d in by),corr=np.mean(corr) if corr else 0))
 write('features',results)
 for r in results:
  if not r['t']:print(r['stage'],r['parameter'],round(r['diff'],4),r['positive'],round(r['corr'],3))
if __name__=='__main__':audit();feature()

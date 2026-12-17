import csv,json,numpy as np
from collections import defaultdict
ts=[4,5,6]
keys='thumb fingers width radius ratio mount_mm angle_deg lateral_deg'.split()
def read(n):
 a=list(csv.DictReader(open(n+'.csv')))
 for r in a:
  for k in r:
   if r[k] and k not in ['name','h','a','b','reason','label','tag']:r[k]=float(r[k])
 return a
def save(n,rows):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def dominates(a,b):
 v=lambda r:np.array([r['stable'],r['all9'],-r['work'],-r['slip']])
 return np.all(v(a)>=v(b)) and np.any(v(a)>v(b))
def roll():
 names=set();summary=[];raw={}
 for f,N,n in [('I',16,90),('G1',16,45),('G2',16,45),('R',16,90),('V',48,36),('H',128,18)]:
  a=read(f);b=read(f+'Raw');assert len(a)==n and len(b)==n*N
  if f in ['G1','G2']:assert all(r['a'] in names and r['b'] in names for r in a)
  if f not in ['H','V']:names.update(r['name'] for r in a)
  for r in a:
   h=sorted([x for x in b if x['name']==r['name']],key=lambda x:(x['h'],x['i']))
   assert len(h)==len({(x['h'],x['i']) for x in h})==N
   assert all(sum(x[k] for x in h)==r[k] for k in ['stable','all9','load','push','twist'])
   if f=='H':
    raw[r['name']]=h
    assert np.isclose(np.median([x['total_mJ'] for x in h if x['stable']]),r['work'])
   for x in h:
    assert x['all9']<=min(x['push'],x['twist'],x['load'])<=x['stable']
  if f in ('G1','G2'):a=read(f+'survival')
  if f not in ['H','V']:
   for t in ts:
    v=[r for r in a if r['t']==t];assert len(v)==30
    summary.append(dict(tag=f,t=t,**{k:np.mean([r[k] for r in v]) for k in ['stable','all9']+keys}))
 assert len(names)==270 and names==set(r['name'] for r in read('checks'))
 save('generation',summary)
 assert all(a['name']==b['name'] for a,b in zip(read('lock'),read('H')))
 a=read('H');rng=np.random.default_rng(3311);compare=[]
 for i,r in enumerate(a):
  r['label']=['initial','evolved','ecoG','random','ecoR','base'][i%6]
  r['pareto']=int(not any(dominates(z,r) for z in a))
  r['within']=int(not any(dominates(z,r) for z in a if z['t']==r['t']))
  r['ratio_tf']=r['thumb']/r['fingers']
  print(r['name'],*[round(r[k],2) for k in ['stable','all9','load','push','twist','work','slip','pareto','ratio_tf']])
 save('front',a)
 for t in ts:
  group=[r for r in a if r['t']==t];g=group[1]
  for y in (group[0],group[3],group[-1]):
   A,B=raw[g['name']],raw[y['name']]
   common=[(r,s) for r,s in zip(A,B) if r['stable'] and s['stable']]
   for k in ['stable','all9','total_mJ','slip']:
    if k in ['stable','all9']:
     d=np.array([r[k]-s[k] for r,s in zip(A,B)]).reshape(4,32)
     boot=sum(rng.choice(z,(5000,32)).mean(1) for z in d)/4;delta=d.mean()
    else:
     d=np.array([r[k]-s[k] for r,s in common]);boot=np.median(rng.choice(d,(5000,len(d))),1);delta=np.median(d)
    low,high=np.percentile(boot,[2.5,97.5])
    compare.append(dict(t=t,G=g['name'],ref=y['name'],metric=k,n=d.size,delta=delta,lo=low,hi=high))
 save('paired',compare)
if __name__=='__main__':roll()

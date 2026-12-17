import numpy as np,csv,json,math
from collections import defaultdict
def dump(n,a):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
def load(n):return json.load(open('input/'+n+'.json'))
def components(y):
 # centered within each condition
 m=y.mean(0);c=y-m;h=c.mean(1)
 noise=c.reshape(len(y),4 if y.shape[1]==160 else 1,-1).var(2,ddof=1).mean()
 H=h@h/len(h);O=m.var();I=((c-h[:,None])**2).mean();V=y.var()
 assert abs(V-H-O-I)<1e-10
 shape=m.reshape(4 if y.shape[1]==160 else 1,-1).mean(1).var()
 ix=c.reshape(len(y),4 if y.shape[1]==160 else 1,-1).mean(2).var(1).mean()
 return dict(rate=y.mean(),H=H/V*100,O=O/V*100,I=I/V*100,shape=shape/V*100,ix=ix/V*100,signal=H-noise/y.shape[1],noise=noise,adj=(H-noise/y.shape[1])/V*100)
def ranks(x):
 a=x[:,:,None];return (a>x[:,None,:]).sum(2)+.5*(a==x[:,None,:]).sum(2)-x.shape[1]/2
def rho(a,b):
 x=ranks(a);y=ranks(b);den=np.sqrt((x*x).sum(1)*(y*y).sum(1))
 return np.divide((x*y).sum(1),den,out=np.full(len(x),np.nan),where=den>0)
def split(a,b,u,v):
 # independent random order for ties
 i=np.argsort(-(a+u),axis=1)[:,:3];j=np.argsort(-(b+v),axis=1)[:,:3]
 return dict(rho=np.nanmean(rho(a,b)),same=(i[:,0]==j[:,0]).mean(),overlap=(i[:,:,None]==j[:,None,:]).sum()/len(a)/3,hit=(i[:,0,None]==j).any(1).mean())
G=load('genes');S=500;D=[];P=[];C=[];H=[];R=[];log=[]
for r in range(1,11):
 rng=np.random.default_rng([3700,r]);raw=defaultdict(dict)
 O=load(str(36101+10*r));grid=sorted((o['shape'],o['i']) for o in O);assert len(set(grid))==160
 for v in csv.DictReader(open(f'input/r{r}_1.csv')):
  assert v['all9']==str(int(v['mask']=='111111111'))
  q=raw[v['name']];key=v['h'],int(v['i']);assert key not in q;q[key]=int(v['all9'])
 assert len(raw)==144 and all(sorted(z)==grid for z in raw.values())
 y={};unique={}
 for name in sorted(raw):
  a=np.array([raw[name][k] for k in grid],float);key=tuple(G[name])
  if key in unique:assert np.array_equal(unique[key],a)
  unique[key]=a;y[name]=a
 z=np.array(list(unique.values()));log.append(dict(rep=r,records=len(y),distinct=len(z),cases=len(y)*160))
 for group,x in [('all',z)]+[(str(t),np.array([v for k,v in unique.items() if k[0]==t])) for t in (4,5,6)]:
  D.append(dict(rep=r,group=group,**components(x)))
 for j in range(4):
  x=z[:,j*40:(j+1)*40];H.append(dict(rep=r,group=grid[j*40][0],**components(x)))
 order=rng.random((S,4,40)).argsort(2)+np.arange(4)[None,:,None]*40
 for v in load(f'lock{r}'):
  names=sorted(v['rank']);assert len(set(names))==24
  a=np.array([y[n] for n in names]);tag=dict(rep=r,t=v['t'],side=v['side'])
  P.append(dict(**tag,**components(a)))
  for n in (8,16,32,48,64,80):
   i=order[:,:,:n//4].reshape(S,n);j=order[:,:,-n//4:].reshape(S,n)
   x=a[:,i].sum(2).T;b=a[:,j].sum(2).T
   R.append(dict(**tag,n=n,**split(x,b,rng.random(x.shape),rng.random(x.shape))))
for name,data in [('variance',D),('pools',P),('shapes',H),('splits',R),('audit',log)]:dump(name,data)
def mean(a,m):return np.mean([v[m] for v in a])
def summary(a,group,metrics):
 out=dict(group=group)
 for m in metrics:
  x=np.array([mean([v for v in a if v['rep']==r],m) for r in range(1,11)])
  d=2.262157*x.std(ddof=1)/np.sqrt(10);out.update({m:x.mean(),m+'_lo':x.mean()-d,m+'_hi':x.mean()+d})
 return out
V=[];U=[]
for label,g in [('all',D),('within',P),('4',D),('5',D),('6',D)]+[(h,H) for h in sorted(set(v['group'] for v in H))]:
 a=g if g is P else [v for v in g if v['group']==label]
 q=summary(a,label,['rate','H','O','I','shape','ix','adj']);V.append(q)
 print(label,*[round(q[m],3) for m in ['rate','H','O','I','shape','ix','adj']])
dump('summary',V)
for n in (8,16,32,48,64,80):
 q=summary([v for v in R if v['n']==n],n,['rho','same','overlap','hit']);U.append(q)
 print(n,*[round(q[m],4) for m in ['rho','rho_lo','rho_hi','same','overlap','hit']])
dump('stability',U);print(sum(v['distinct'] for v in log))

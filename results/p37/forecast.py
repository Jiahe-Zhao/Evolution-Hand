import csv,numpy as np
p=list(csv.DictReader(open('pools.csv')));z=list(csv.DictReader(open('splits.csv')))
rng=np.random.default_rng(374)
idx=rng.integers(10,size=(5000,10))
out=[]
ratios=[]
for t in ['all','4','5','6']:
 def pick(a,r):return [v for v in a if int(v['rep'])==r and t in ('all',v['t'])]
 def avg(a,m):return np.mean([float(v[m]) for v in a])
 a,b=np.array([[avg(pick(p,r),m) for r in range(1,11)] for m in ['signal','noise']])
 ratio=b.mean()/a.mean();boot=b[idx].mean(1)/np.maximum(0,a[idx].mean(1))
 if t!="all":ratios.append(np.r_[ratio,boot])
 def pred(n):return 6/np.pi*np.arcsin(.5*n/(n+ratio))
 obs=np.array([[avg([v for v in pick(z,r) if int(v['n'])==n],'rho') for r in range(1,11)] for n in (16,32,48,64,80)])
 print(t,ratio,obs.mean(1),pred(np.array([16,32,48,64,80])),pred(160))
 for goal in (.6,.7,.8,.9):
  x=2*np.sin(np.pi*goal/6);f=x/(1-x)
  l,h=np.percentile(boot*f,[2.5,97.5]);n=4*np.ceil(ratio*f/4)
  out.append(dict(group=t,target=goal,n=n,low=l,high=h,rho160=pred(160),obs80=obs[-1].mean(),pred80=pred(80)))
  if goal==.8 or t=='all':print(goal,n,l,h)
a=np.array(ratios);l=np.zeros(a.shape[1]);h=l+100000
for _ in range(35):
 n=(l+h)/2;low=(6/np.pi*np.arcsin(.5*n/(n+a))).mean(0)<.8;l[low]=n[low];h[~low]=n[~low]
v=dict(group="balanced",target=.8,n=4*np.ceil(h[0]/4),low=np.percentile(h[1:],2.5),high=np.percentile(h[1:],97.5),rho160=np.mean([v["rho160"] for v in out[4:]]),obs80=np.mean([v["obs80"] for v in out[4:]]),pred80=np.mean([v["pred80"] for v in out[4:]]));print(v);out.append(v)
with open('forecast.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)

from common import *
def choose(score,ix):
 # score dimensions are candidates x cases. Slice same cases for every candidate.
 all9,held,work,slip=score
 n=all9[:,ix].sum(2);s=held[:,ix].sum(2)
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  q=[np.nan_to_num(np.nanmedian(v[:,ix],axis=2),nan=1e6) for v in [work,slip]]
 return np.lexsort((q[1],q[0],-s,-n),axis=0)[0]
def reliability():
 A=[];N=500
 for r in R:
  bank=raw(r,7)
  rng=np.random.default_rng([3380,r])
  order=np.argsort(rng.uniform(size=(N,4,12)),axis=2)+12*np.arange(4)[None,:,None]
  ix=[order[:,:,4*j:4*j+4].reshape(N,16) for j in range(3)]
  for s in 'ER':
   for t in T:
    v=[z for z in bank if z['side']==s and z['t']==t];names=[z['name'] for z in rows(r,7) if z['side']==s and z['t']==t]
    a=[sorted([z for z in v if z['name']==n],key=lambda z:(z['h'],z['i'])) for n in names]
    assert len(a)==3 and all(len(m)==48 for m in a)
    score=[np.array([[x[k] if x['stable'] or k in ['stable','all9'] else np.nan for x in m] for m in a]) for k in ['all9','stable','total_mJ','slip']]
    y=score[0][:,ix[2]].mean(2)
    for size in [8,16]:
     choice=[choose(score,order[:,:,4*j:4*j+size//4].reshape(N,size)) for j in [0,1]]
     rates=[y[c,np.arange(N)] for c in choice]
     A.append(dict(rep=r,t=t,side=s,size=size,agree=np.mean(choice[0]==choice[1]),rate=np.mean(rates),regret=np.mean(y.max(0))-np.mean(rates)))
 put('reliability',A)
 out=[]
 for k in ['agree','rate','regret']:
  avg=lambda r,n:np.mean([v[k] for v in A if v['rep']==r and v['size']==n])*100
  by=np.array([[avg(r,n) for r in R] for n in [8,16]])
  out.append(dict(metric=k,short=by[0].mean(),long=by[1].mean(),**stats(by[1]-by[0])))
  print(k,by.mean(1),out[-1]['lo'],out[-1]['hi'])
 put('reliability_summary',out)
if __name__=='__main__':reliability()

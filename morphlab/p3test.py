from morphlab.p3evo import children,select,N,LO,HI,fronts
from morphlab.p3pick import hv,front,np
from itertools import combinations
def check():
 rng=np.random.default_rng(811)
 for n in [1,3,5,8]:
  Y=rng.integers(0,5,(n,4))/4
  exact=sum((-1)**(k+1)*sum(np.prod(np.min(Y[list(i)],0)) for i in combinations(range(n),k)) for k in range(1,n+1))
  assert abs(hv(front(Y))-exact)<1e-10
  a,_=fronts(Y)
  for j,y in enumerate(Y):
   mask=np.all(Y>=y,1)&np.any(Y>y,1)
   assert a[j]==1+max(a[mask],default=-1)
 for seed in range(3):
  rng=np.random.default_rng(seed)
  def evaluate(g):
   y=(g-LO)/(HI-LO);z=1+9*y[1:].mean()
   return dict(g=g,score=[1-y[0],1-z*(1-np.sqrt(y[0]/z))])
  pop=[evaluate(a) for a in rng.uniform(LO,HI,(64,8))]
  seen={tuple(x['g'].round(8)) for x in pop}
  for i in range(79):
   p=children(pop,rng,seen)
   assert np.all(p>=LO) and np.all(p<=HI)
   pop=select(pop+[evaluate(a) for a in p],rng)
  assert len(seen)==5120
  y=np.array([v['score'] for v in pop]);h=hv(front(y.clip(0,1)))
  print('ZDT1 8D',seed,'HV',round(h,5),'ideal',2/3)
  assert .60<h<2/3
if __name__=='__main__':check()

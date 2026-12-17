from morphlab import cross as c
from morphlab.cross import *
def runfixed(r):
 case,n,k,p=r
 c.hand=n;c.policy=case
 a=F.sim(n,k,int(p),True) if k in F.tasks else I.simulate(n,k,int(p),True)[0]
 return dict(policy=case,**a)
if __name__=='__main__':
 for task in ['ind','force']:
  refs=[r for r in H.read(out/(task+'.csv')) if r['policy']=='25']
  with Pool(18) as pool,open(out/(task+'fixed.csv'),'w') as f:
   z=pool.map(runfixed,[(p,r['name'],r['task'],r['profile']) for r in refs for p in policies])
   w=csv.DictWriter(f,fieldnames=z[0]);w.writeheader();w.writerows(z)

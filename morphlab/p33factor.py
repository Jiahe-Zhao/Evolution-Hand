from morphlab.p33round import *
def makegroup(r):
 rng=np.random.default_rng([33600,r])
 for q in range(40):
  g=np.array([1.,1,1,1,1,0,0,10]) if r==1 and q==0 else rng.uniform(lo,hi)
  group=[]
  for t in [4,5,6]:
   for a in [0,1]:
    for b in [0,1]:
     y=g.copy();y[3]=1-.08*b;y[5]=-5.*a
     z=spec(t,f'F{r}_{q}_{t}_{a}{b}',y)
     if build((t,z['name'],y))=='ok':group.append(dict(z,side=f'M{a}D{b}'))
  if len(group)==12:return group
 raise RuntimeError(r)
if __name__=='__main__':
 setup()
 with Pool(5) as pool:
  for r in range(1,7):
   group=makegroup(r)
   assess(pool,10+r,9,group,8)

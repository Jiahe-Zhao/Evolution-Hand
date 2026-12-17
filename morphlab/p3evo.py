from morphlab.p3fast import *
from multiprocessing import Pool
from scipy.stats import qmc
import sys
N=64
def fronts(Y):
 dom=np.all(Y[:,None]>=Y[None],2)&np.any(Y[:,None]>Y[None],2)
 left=np.ones(len(Y),bool);rank=np.zeros(len(Y),int);crowd=np.zeros(len(Y));level=0
 while left.any():
  f=np.where(left&~dom[left].any(0))[0];assert len(f)
  rank[f]=level;level+=1;left[f]=False
  for y in Y.T:
   z=f[np.argsort(y[f],kind='stable')];r=np.ptp(y[z])
   if r>0:
    crowd[z[[0,-1]]]=np.inf
    crowd[z[1:-1]]+=(y[z[2:]]-y[z[:-2]])/r
 return rank,crowd
def select(pop,rng):
 rng.shuffle(pop);Y=np.array([r['score'] for r in pop]);rank,cd=fronts(Y)
 return [pop[i] for i in np.lexsort((-cd,rank))[:N]]
def children(pop,rng,seen):
 Y=np.array([r['score'] for r in pop]);rank,cd=fronts(Y)
 def tour():
  k=min(rng.choice(len(pop),2,replace=False),key=lambda j:(rank[j],-cd[j]))
  return (np.array(pop[k]['g'])-LO)/(HI-LO)
 a=[]
 while len(a)<N:
  x,y=tour(),tour();lo=np.minimum(x,y);hi=np.maximum(x,y);d=hi-lo
  if rng.random()<.9:
   mask=(rng.random(8)<.5)&(d>1e-12);u=rng.random(8)
   def spread(bound):
    alpha=2-(1+2*bound/np.maximum(d,1e-12))**-16
    return np.where(u<=1/alpha,u*alpha,1/(2-u*alpha))**(1/16)
   l=(lo+hi-spread(lo)*d)/2;h=(lo+hi+spread(1-hi)*d)/2
   flip=rng.random(8)<.5;x=np.where(mask,np.where(flip,l,h),x);y=np.where(mask,np.where(flip,h,l),y)
  for v in [x,y]:
   u=rng.random(8);z=np.where(u<.5,(2*u+(1-2*u)*(1-v)**21)**(1/21)-1,1-(2*(1-u)+(2*u-1)*v**21)**(1/21))
   g=np.clip(LO+np.clip(v+np.where(rng.random(8)<.125,z,0),0,1)*(HI-LO),LO,HI)
   key=tuple(g.round(8))
   if key not in seen and len(a)<N:a.append(g);seen.add(key)
 return a
def main():
 seed=121601;rng=np.random.default_rng(seed);base=np.random.default_rng(seed+1);start=time.time()
 def run(tag,genes):
  path=out/(tag+'.json')
  if path.exists():
   a=json.loads(path.read_text());assert np.allclose(genes,[r['g'] for r in a],rtol=0,atol=1e-12);return a
  a=list(pool.imap(evaluate,[(f'{tag}_{i:02}',g) for i,g in enumerate(genes)]))
  path.with_suffix('.tmp').write_text(json.dumps(a,default=lambda t:t.item()));path.with_suffix('.tmp').replace(path)
  print(tag,round(time.time()-start,1),sum(r['valid'] for r in a),np.max([r['score'] for r in a],axis=0),flush=True)
  return a
 with Pool(22) as pool:
  genes=qmc.scale(qmc.LatinHypercube(8,seed=seed).random(N),LO,HI)
  pop=run('G01',genes);seen={tuple(g.round(8)) for g in genes}
  for i in range(2,21):
   a=run('G%02d'%i,children(pop,rng,seen));pop=select(pop+a,rng)
   (out/('survivors%02d.txt'%i)).write_text('\n'.join(r['id'] for r in pop))
  for i in range(2,21):run('R%02d'%i,base.uniform(LO,HI,(N,8)))
if __name__=='__main__':main()

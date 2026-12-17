from morphlab.p3pick import *
from morphlab.p3evo import fronts
from morphlab import p3fast as f
from multiprocessing import Pool
def run(r):
 n=r['id'];x,vol=f.create(r['g']);f.I.screenmodel=f.compile(x)
 def model(n,h,D):
  a=f.compile(x,h,D);return a,f.mj.MjData(a)
 f.P.get.cache_clear();f.P.model=f.W.model=model
 pin=[f.P.run((n,h,k)) for h,k in zip(f.P.modes,[10,3,9,11])]
 wrap=[f.W.test((n,h,D,k)) for h,D,k in [('sphere',42,'f14'),('sphere',62,'f1'),('cylinder',58,'r2')]]
 ind=[f.I.simulate(n,t,0,True)[0] for t in ['single','async']]
 b=[np.mean([a[3] for a in pin]),np.mean([z[4] for z in wrap]),np.mean([u['events']/u['total'] if u['pen']<=.8 else 0 for u in ind]),100/(100+vol)]
 return dict(id=n,pin=' '.join(a[4] for a in pin),hold=' '.join(z[5] for z in wrap),**dict(zip(['pinch','wrap','ind','space'],b)))
if __name__=='__main__':
 tag=sys.argv[1];a=archive(tag,20)
 # Identical archive pruning for both methods, including their shared first batch.
 rng=np.random.default_rng(802);rng.shuffle(a)
 ranks,cd=fronts(np.array([r['score'] for r in a]))
 selected=[a[i] for i in np.lexsort((-cd,ranks))[:64]]
 with Pool(int(sys.argv[2])) as pool,open(out/(tag+'blind.csv'),'w') as z:
  w=None
  for r in pool.imap(run,selected):
   if not w:w=csv.DictWriter(z,fieldnames=r);w.writeheader()
   w.writerow(r);z.flush()

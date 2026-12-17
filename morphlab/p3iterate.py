from morphlab import p3fast as f
from morphlab.p3pick import *
from multiprocessing import Pool
def one(arg):
 tag,r,stage=arg
 n=r['id'];x,vol=f.create(r['g']);f.I.screenmodel=f.compile(x)
 def model(n,h,D):
  a=f.compile(x,h,D);return a,f.mj.MjData(a)
 f.P.get.cache_clear();f.P.model=f.W.model=model
 ks=[421,422] if not stage else [921,922,923]
 diam=[38,56] if not stage else [44,64]
 pin=[f.P.run((n,h,k)) for h in f.P.modes for k in ks]
 wrap=[f.W.test((n,h,D,k)) for h,k in ([('sphere','f19'),('cylinder','r11')] if not stage else [('sphere','f23'),('cylinder','r7')]) for D in diam]
 ind=[f.I.simulate(n,t,2 if not stage else 4,bool(stage))[0] for t in ['single','async','isolate']]
 b=[np.mean([a[3] for a in pin]),np.mean([z[4] for z in wrap]),np.mean([u['events']/u['total'] if u['pen']<=.8 else 0 for u in ind])]
 return dict(tag=tag,id=n,stage=stage,score0=quality(r),pin=b[0],wrap=b[1],ind=b[2],score=quality(dict(score=b)),mean=np.mean(b))
if __name__=='__main__':
 def choose(tag):
  ids={r['id'] for r in csv.DictReader(open(out/(tag+'blind.csv')))}
  return [(tag,r,0) for r in archive(tag,20) if r['id'] in ids]
 args=choose('G')+choose('R');assert len(args)==128
 with Pool(20) as pool:
  rows=list(pool.imap(one,args))
  with open(out/'rescreen.csv','w') as z:
   w=csv.DictWriter(z,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
  jobs=[]
  for tag in 'GR':
   A=[r for r in rows if r['tag']==tag]
   a={r['id'] for r in sorted(A,key=lambda r:-r['score0'])[:12]}
   b={r['id'] for r in sorted(A,key=lambda r:-(.3*r['score0']+.7*r['score']))[:12]}
   for r in A:r.update(raw=int(r['id'] in a),updated=int(r['id'] in b))
   jobs.extend((t,r,1) for t,r,_ in args if t==tag and r['id'] in a|b)
  tests=list(pool.imap(one,jobs))
  with open(out/'finaltest.csv','w') as z:
   w=csv.DictWriter(z,fieldnames=list(tests[0])+['raw','updated']);w.writeheader()
   for r in tests:
    a=next(v for v in rows if v['id']==r['id'])
    w.writerow(dict(r,raw=a['raw'],updated=a['updated']))

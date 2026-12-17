from morphlab.p3pick import *
from morphlab import p3fast as f
from multiprocessing import Pool
def assess(r):
 n=r['id'];x,_=f.create(r['g']);f.I.screenmodel=f.compile(x)
 def model(n,h,D):
  a=f.compile(x,h,D);return a,f.mj.MjData(a)
 f.P.get.cache_clear();f.P.model=f.W.model=model
 pin=[f.P.run((n,t,k))[3] for t in f.P.modes for k in [364,365,366]]
 wrap=[f.W.test((n,s,d,b))[4] for s in ['sphere','cylinder'] for d in [45,55,65] for b in ['f14' if s=='sphere' else 'r14']]
 ind=[f.I.simulate(n,t,2,False)[0] for t in ['single','async','isolate']]
 scores=[np.mean(pin),np.mean(wrap),np.mean([a['events']/a['total'] if a['pen']<=.8 else 0 for a in ind])]
 return dict(r,check=scores,testQuality=quality(dict(score=scores)),pincheck=pin,wrapcheck=wrap)
if __name__=='__main__':
 tag=sys.argv[1];v=[r for r in archive(tag,20) if r['valid']]
 chosen=json.load(open(out/(tag+'pick.json')));candidates=list(chosen)
 for r in sorted(v,key=quality,reverse=True):
  if all(np.linalg.norm((np.array(r['g'])-a['g'])/[.55,.55,.55,.50,.40,20,50,30])>.12 for a in candidates):candidates.append(r)
  if len(candidates)==12:break
 assert len(candidates)==12
 with Pool(10) as pool:verified=pool.map(assess,candidates)
 (out/(tag+'robust.json')).write_text(json.dumps(verified,default=lambda x:x.item()))
 best=max(verified,key=lambda r:r['testQuality'])
 if best in verified[:4]:
  best=max(verified[4:],key=lambda r:r['testQuality'])
 chosen.append(dict(best,role='reserve',name='P3'+tag+'4'))
 (out/(tag+'pick.json')).write_text(json.dumps(chosen,indent=1,default=lambda x:x.item()))
 print([(a['id'],round(a['testQuality'],3)) for a in sorted(verified,key=lambda v:-v['testQuality'])])

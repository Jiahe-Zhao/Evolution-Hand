from morphlab.p33rr import *
from collections import defaultdict
from morphlab import p33audit as check
def setup():
 E.root=H.root=folder
 H.hand.cache_clear()
def spec(t,name,g,a='',b=''):
 return dict(t=t,name=name,a=a,b=b,**dict(zip(keys,g)))
def candidates(pool,r,k,method,parents):
 rng=np.random.default_rng([3350,r,k,ord(method)])
 N=30 if k==0 else 5;result=[];fails=[]
 todo=[t for t in [4,5,6] for _ in range(N)]
 index=0
 while todo:
  batch=[]
  for t in todo:
   name=f'U{r}{method}{k}_{t}_{index:03d}';index+=1;A=B0=''
   if method=='E':
    p=parents[t,method];a,b=[p[i] for i in rng.integers(0,3,2)]
    A=a['name'];B0=b['name']
    u=rng.uniform(-.15,1.15,8);mask=rng.random(8)<.5;mask[rng.integers(8)]=True
    g=np.clip(u*E.gene(a)+(1-u)*E.gene(b)+rng.normal(0,.11,8)*mask*(hi-lo),lo,hi)
   else:g=rng.uniform(lo,hi)
   batch.append(spec(t,name,g,A,B0))
  todo=[]
  for z,status in zip(batch,pool.map(build,[(v['t'],v['name'],E.gene(v)) for v in batch])):
   if status=='ok' and not any(np.allclose(E.gene(z),E.gene(v)) for v in result+parents.get((z['t'],method),[])):result.append(z)
   else:todo.append(z['t']);fails.append((z['name'],status))
 return result,fails
def trial(pool,r,k,group,n):
 tag=f's{r}_{k}';seed=33500+10*r+k
 O=E.bank(pool,seed,n)
 now=time.time()
 raw=list(pool.imap_unordered(fast,[(a['t'],a['name'],o) for a in group for o in O],chunksize=2))
 raw.sort(key=lambda a:(a['name'],a['h'],a['i']));E.dump(tag+'raw',raw)
 D=defaultdict(list)
 for j in raw:D[j['name']].append(j)
 result=[]
 for z in group:
  a=D[z['name']];ok=[u for u in a if u['stable']];assert len(a)==4*n
  result.append(dict(spec(z['t'],z['name'],E.gene(z),z['a'],z['b']),rep=r,stage=k,bank=seed,N=len(a),**{key:sum(j[key] for j in a) for key in ['valid','stable','all9','push','load','twist']},work=np.median([u['total_mJ'] for u in ok]) if ok else 1e6,slip=np.median([u['slip'] for u in ok]) if ok else 1e6))
 E.dump(tag,result);print(tag,len(raw),round(time.time()-now,1),'s',flush=True)
 return result
def checkpoint(r,k,state):
 p=folder/f'state{r}_{k}.json';tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(state,default=float));tmp.replace(p)
def start(pool,r):
 z=folder/f'state{r}_0.json'
 if z.exists():return
 ini,f=candidates(pool,r,0,'I',{})
 a=trial(pool,r,0,ini,2);sel=[]
 for t in [4,5,6]:
  top=E.select([v for v in a if v['t']==t])[:3]
  for method in ['E','R']:
   sel.extend(dict(x,side=method) for x in top)
 checkpoint(r,0,dict(sel=sel,fail=f))
if __name__=='__main__':
 setup()
 with Pool(24) as pool:
  for r in range(1,7):start(pool,r)

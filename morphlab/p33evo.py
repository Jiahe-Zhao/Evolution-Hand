from morphlab.p33hand import *
from collections import defaultdict
rng=np.random.default_rng(3301)
def dump(file,rows):
 with (root/(file+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def bank(pool,seed,N):
 v=pool.map(position,[sample(h,seed,i) for i in range(N) for h in shapes])
 (root/f'{seed}.json').write_text(json.dumps(v));return v
def assess(pool,group,O,tag):
 rows=list(pool.imap_unordered(task,[(r['t'],r['name'],o) for r in group for o in O],chunksize=2))
 rows.sort(key=lambda a:(a['name'],a['h'],a['i']));dump(tag+'Raw',rows)
 data=defaultdict(list)
 for a in rows:data[a['name']].append(a)
 out=[]
 for r in group:
  a=data[r['name']];assert len(a)==len(O)
  ok=[j for j in a if j['stable']]
  out.append(dict(r,N=len(a),**{k:sum(j[k] for j in a) for k in ['valid','stable','all9','load','push','twist']},work=np.median([j['total_mJ'] for j in ok]) if ok else 1e6,slip=np.median([j['slip'] for j in ok]) if ok else 1e6))
 dump(tag,out)
 for t in [4,5,6]:
  a=[j for j in out if j['t']==t];print(tag,t,len(a),max(j['stable'] for j in a),max(j['all9'] for j in a))
 return out
def select(a):
 # NSGA-II rank then crowding. Require a minimum number of successes for cost statistics.
 V=np.array([[r['stable'],r['all9'],-r['work'],-r['slip']] for r in a])
 passable=V[:,0]>=np.array([max(3,r['N']/8) for r in a])
 win=(V[:,None,:]>=V[None,:,:]).all(2)&(V[:,None,:]>V[None,:,:]).any(2)
 win[passable,:]|=(~passable)[None,:];win[~passable,:]&=(~passable)[None,:]
 ids=np.arange(len(a));ordered=[];rank=0
 while len(ids):
  keep=~win[ids][:,ids].any(axis=0);front=ids[keep];ids=ids[~keep];rank+=1
  assert len(front)
  crowd=np.zeros(len(front))
  for k in range(4):
   x=V[front,k];idx=x.argsort();span=x.max()-x.min()
   if span>0:
    crowd[idx[0]]=crowd[idx[-1]]=1e9
    crowd[idx[1:-1]]+=(x[idx[2:]]-x[idx[:-2]])/span
  for j in np.argsort(-crowd):ordered.append(dict(a[front[j]],rank=rank,crowd=crowd[j]))
 return ordered
def gene(r):return np.array([r[k] for k in keys])
def population(pool,tag,N,parents=None):
 R=[]
 for t in [4,5,6]:
  cur=[];idx=0
  while len(cur)<N:
   c=[]
   for _ in range(N-len(cur)):
    pair=['',''];g=rng.uniform(lo,hi)
    if parents:
     a,b=[parents[t][i] for i in rng.integers(0,30,(2,3)).min(1)]
     pair=[a['name'],b['name']];w=rng.uniform(-.15,1.15,8);mask=rng.random(8)<.5;mask[rng.integers(8)]=True
     g=np.clip(w*gene(a)+(1-w)*gene(b)+(hi-lo)*rng.normal(0,.105,8)*mask,lo,hi)
    name=f'{tag}_{t}_{idx:02}';idx+=1;c.append(dict(t=t,name=name,a=pair[0],b=pair[1],**dict(zip(keys,g))))
   for j,ok in zip(c,pool.map(build,[(t,v['name'],gene(v)) for v in c])):
    if ok=='ok' and not any(np.allclose(gene(v),gene(j)) for v in cur):cur.append(j)
    else:print('reject',j['name'],ok)
  R+=cur
 return R
if __name__=='__main__':
 with Pool(22) as pool:
  O=bank(pool,3302,4);initial=assess(pool,population(pool,'I',30),O,'I')
  P={t:select([j for j in initial if j['t']==t]) for t in (4,5,6)}
  for tag in ['G1','G2']:
   new=assess(pool,population(pool,tag,15,P),O,tag)
   P={t:select(P[t]+[j for j in new if j['t']==t])[:30] for t in (4,5,6)}
   dump(tag+'survival',sum(P.values(),[]))
  assess(pool,population(pool,'R',30),O,'R')

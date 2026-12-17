from morphlab.p33cycle import *
from morphlab.p33round import scored
folder=Path('results/p34');folder.mkdir(exist_ok=True)
TS=(4,5,6);RS=range(1,11)
def init():
 H.root=E.root=folder;H.hand.cache_clear()
def file(r,k):return folder/f's{r}_{k}.json'
def read(r,k):return json.loads(file(r,k).read_text())
def propose(pool,r,k,side,parents):
 rng=np.random.default_rng([3410,r,k,ord(dict(A="R",B="E",C="R",D="E").get(side,side))])
 todo=[t for t in TS for _ in range(12 if not k else (2 if side in "AB" else 4))];batch=[];failed=[];count=0
 while todo:
  cur=[]
  for t in todo:
   u=rng.uniform(lo,hi);a=b=''
   if side in 'BD':
    v,w=parents[t];a,b=v['name'],w['name']
    weight=rng.uniform(-.15,1.15,8);mask=rng.random(8)<.5;mask[rng.integers(8)]=True
    u=np.clip(weight*E.gene(v)+(1-weight)*E.gene(w)+rng.normal(0,.11,8)*mask*(hi-lo),lo,hi)
   name=f'P{r}{side}{k}_{t}_{count:03d}';count+=1
   cur.append(dict(spec(t,name,u,a,b),side=side,born=k))
  todo=[]
  for c,status in zip(cur,pool.map(build,[(c['t'],c['name'],E.gene(c)) for c in cur])):
   if status=='ok' and all(not np.allclose(E.gene(c),E.gene(x)) for x in batch+parents.get(c['t'],[])):batch.append(c)
   else:todo.append(c['t']);failed.append([c['name'],status])
 return batch,failed
def trial(pool,r,k,group,fail):
 tag=f's{r}_{k}';seed=34100+r*10+k;n=4 if k<7 else 12 if k==7 else 32
 O=E.bank(pool,seed,n);st=time.time()
 raw=list(pool.imap_unordered(scored,[(v['side'],v['t'],v['name'],o) for v in group for o in O],chunksize=2))
 raw.sort(key=lambda z:(z['side'],z['name'],z['h'],z['i']))
 E.dump(tag+'raw',raw)
 agg=defaultdict(list)
 for a in raw:agg[a['side'],a['name']].append(a)
 rows=[]
 for v in group:
  z=agg[v['side'],v['name']];assert len(z)==4*n
  u=[x for x in z if x['stable']]
  rows.append(dict(v,rep=r,stage=k,bank=seed,N=len(z),**{j:sum(x[j] for x in z) for j in ['valid','stable','all9','load','push','twist']},work=np.median([x['total_mJ'] for x in u]) if u else 1e6,slip=np.median([x['slip'] for x in u]) if u else 1e6))
 E.dump(tag,rows)
 p=file(r,k);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(rows=rows,fail=fail)));tmp.replace(p)
 print(tag,len(raw),round(time.time()-st,1),flush=True)
if __name__=='__main__':
 init()
 with Pool(24) as pool:
  for r in RS:
   if not file(r,0).exists():trial(pool,r,0,*propose(pool,r,0,'I',{}))

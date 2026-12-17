from morphlab.p33cycle import *
import os
def state(r,k):
 return folder/f'state{r}_{k}.json'
def scored(arg):
 side,t,name,o=arg
 return dict(side=side,**fast((t,name,o)))
def assess(pool,r,k,group,n):
 tag=f's{r}_{k}';seed=33500+10*r+k;O=E.bank(pool,seed,n);now=time.time()
 raw=list(pool.imap_unordered(scored,[(v['side'],v['t'],v['name'],o) for v in group for o in O],chunksize=2))
 raw.sort(key=lambda a:(a['side'],a['name'],a['h'],a['i']));E.dump(tag+'raw',raw)
 D=defaultdict(list)
 for j in raw:D[j['side'],j['name']].append(j)
 result=[]
 for z in group:
  a=D[z['side'],z['name']];ok=[u for u in a if u['stable']];assert len(a)==4*n
  result.append(dict(spec(z['t'],z['name'],E.gene(z),z['a'],z['b']),side=z['side'],rep=r,stage=k,bank=seed,N=len(a),**{key:sum(j[key] for j in a) for key in ['valid','stable','all9','push','load','twist']},work=np.median([u['total_mJ'] for u in ok]) if ok else 1e6,slip=np.median([u['slip'] for u in ok]) if ok else 1e6))
 E.dump(tag,result);print(tag,len(raw),round(time.time()-now,1),'s',flush=True)
 return result
def advance(pool,r,k):
 if state(r,k).exists():return
 prev=json.loads(state(r,k-1).read_text())['sel'];group=prev.copy();fails=[]
 if k<=6:
  parents={(t,side):[z for z in prev if z['t']==t and z['side']==side] for t in [4,5,6] for side in 'ER'}
  for side in 'ER':
   g,f=candidates(pool,r,k,side,parents);fails+=f;group+=[dict(z,side=side) for z in g]
 if k==8:
  starts=json.loads(state(r,0).read_text())['sel']
  for t in [4,5,6]:
   group.append(dict(max([z for z in starts if z['t']==t],key=lambda z:(z['all9'],z['stable'],-z['work'])),side='I'))
 a=assess(pool,r,k,group,2 if k<7 else 8 if k==7 else 32)
 sel=[]
 if k<8:
  for t in [4,5,6]:
   for side in 'ER':
    v=[z for z in a if z['side']==side and z['t']==t]
    if k==7:sel.append(max(v,key=lambda z:(z['all9'],z['stable'],-z['work'],-z['slip'])))
    else:sel+=E.select(v)[:3]
 checkpoint(r,k,dict(sel=sel,fail=fails))
if __name__=='__main__':
 setup()
 with Pool(24) as pool:
  for k in range(1,9):
   for r in range(1,7):
    assert state(r,k-1).exists()
    advance(pool,r,k)

from morphlab.p35init import *
from morphlab.p33verify import verify
import hashlib
out=Path('results/p36')
def save(p,a):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(a));q.replace(p)
def execute(pool,r,k,names):
 tag=f'r{r}_{k}'
 p=out/(tag+'.json')
 if p.exists():return json.loads(p.read_text())
 O=E.bank(pool,36100+10*r+k,40 if k==1 else 64)
 rows={}
 for i,(name,t) in enumerate(sorted(names.items())):
  a=pool.map(scored,[('X',t,name,o) for o in O],chunksize=1)
  u=[v for v in a if v['stable']]
  rows[name]=[sum(v['all9'] for v in a),len(u),-np.median([v['total_mJ'] for v in u]) if u else -1e6,-np.median([v['slip'] for v in u]) if u else -1e6]
  if i==0:f=open(out/(tag+'.csv'),'w');w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader()
  w.writerows(a)
  if i%20==19:print(tag,i+1,time.ctime(),flush=True)
 f.close();save(p,rows);print(tag,'done',len(rows),time.ctime(),flush=True);return rows
def main():
 init();E.root=out;out.mkdir(exist_ok=True)
 with Pool(24) as pool:
  for r in RS:
   old=json.loads((folder/f'lock{r}.json').read_text())
   a=[v for k in range(7) for v in read(r,k)['rows'] if v['born']==k]
   assert len(a)==144
   names={v['name']:v['t'] for v in a}
   score=execute(pool,r,1,names);sets=[];test={}
   for v in old:
    t=v['t'];s=v['side'];o=v['name']
    g=[q['name'] for q in a if q['t']==t and q['side'] in ('I',s)]
    f=[q['name'] for q in read(r,7)['rows'] if q['t']==t and q['side']==s]
    assert len(g)==24 and len(f)==3 and o in f
    rank=sorted(g,key=score.get,reverse=True)
    best=rank[0];fin=max(f,key=score.get)
    sets.append(dict(rep=r,t=t,side=s,original=o,finalists=f,rank=rank,best=best,fin=fin))
    for name in (o,best,fin):test[name]=t
   p=out/f'lock{r}.json'
   if p.exists():assert json.loads(p.read_text())==sets
   else:save(p,sets)
   execute(pool,r,2,test)
   cases=[]
   for k in (1,2):
    O=json.load(open(out/f'{36100+10*r+k}.json'))
    raw=list(csv.DictReader(open(out/f'r{r}_{k}.csv')))
    for t in TS:
     for stable,ok in [('1','1'),('1','0'),('0','0')]:
      for q in [x for x in raw if x['t']==str(t) and x['stable']==stable and x['all9']==ok and x['valid']=='1'][::37][:3]:
       cases.append((t,q['name'],next(o for o in O if o['shape']==q['h'] and o['i']==int(q['i'])),q))
   E.dump(f'replay{r}',pool.map(verify,cases));print('verified',r,len(cases),flush=True)
if __name__=='__main__':main()

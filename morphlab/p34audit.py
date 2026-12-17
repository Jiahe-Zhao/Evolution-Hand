from morphlab.p34init import *
from morphlab.p33verify import verify
import hashlib,tarfile
def audit():
 init()
 group={};cases=[]
 for r in RS:
  for k in range(9):
   if not file(r,k).exists():continue
   a=read(r,k)['rows']
   for v in a:group[v['name']]=v
   if k not in [0,6,7,8]:continue
   O=json.load(open(folder/f'{34100+10*r+k}.json'))
   rows=list(csv.DictReader(open(folder/f's{r}_{k}raw.csv')))
   for t in TS:
    for s in ('I' if k==0 else 'ABCD'):
     cand=[v for v in rows if v['side']==s and int(v['t'])==t]
     for fn in [lambda x:x['all9']=='1',lambda x:x['stable']=='1' and x['all9']=='0',lambda x:x['stable']=='0' and x['valid']=='1']:
      v=next((u for u in cand if fn(u)),None)
      if v:cases.append((t,v['name'],next(o for o in O if o['shape']==v['h'] and o['i']==int(v['i'])),v))
 assert len(group)==2520
 with Pool(22) as pool:
  if sys.argv[1]=='geo':
   g=pool.map(check.audit,list(group.values()));E.dump('geometry',g);print('geometry',len(g))
  else:
   assert file(10,8).exists()
   z=pool.map(verify,cases);E.dump('replay',z);print('replay',len(z))
   selected=[v for r in RS for v in read(r,8)['rows']]
   with tarfile.open(folder/'models.tar.gz','w:gz') as f:
    for n in sorted({v['name'] for v in selected}):
     p=folder/(n+'.xml');f.add(p,arcname=p.name)
     for v in selected:
      if v['name']==n:v['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    p=folder/'selected.json';p.write_text(json.dumps(selected));f.add(p,arcname=p.name)
if __name__=='__main__':audit()

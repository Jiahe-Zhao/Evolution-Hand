from morphlab.p42d import *
from morphlab.p42search import plan as original
def check(arg):
 name,r,o,want=arg
 m=model(name,o)
 rng=np.random.default_rng([423,r,o['i'],shapes.index(o['shape'])])
 for n,p in zip([12,48,192],original(m,o,rng)):
  cid=int(want[0]['B'+str(n)])
  if cid>=384:continue
  assert p[3][2]==cid
  actual=execute(m,o,p,4)
  row=next(x for x in want if int(x['cid'])==cid)
  for k in ['mask','stable','depth','drift','slip','contact','stop']:assert str(actual[k])==row[k]
 rows=task((name,r,o))
 assert [{k:str(v) for k,v in row.items() if k in want[0]} for row in rows]==want
 return len(rows)
if __name__=='__main__':
 args=[]
 for r in (41,42,43,44):
  objects=json.load(open(out/f'objects{r}.json'))
  rows=list(csv.DictReader(open(out/f'run{r}_0.csv')))
  for name in hands:
   for o in objects[:4]:
    want=[v for v in rows if v['h']==o['shape'] and int(v['i'])==0 and v['name']==name]
    args.append((name,r,o,want))
 with Pool(int(__import__('os').getenv('MORPHLAB_WORKERS','4'))) as p:print(len(args),sum(p.map(check,args)))

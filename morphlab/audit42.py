from morphlab.p42 import *
jobs=[];truth=[]
for r in (1,2,3):
 bank=json.load(open(out/f'b50_{r}.json'))
 a=list(csv.DictReader(open(out/f'b50_{r}.csv')))
 for name in sorted(set(v['name'] for v in a)):
  g=[v for v in a if v['name']==name]
  for valid in ['1','0']:
   choices=[v for v in g if v['all9']==valid]
   if not choices:continue
   v=choices[(r*19)%len(choices)]
   o=next(o for o in bank if o['shape']==v['h'] and o['i']==int(v['i']))
   jobs.append((name,r,o));truth.append([u for u in g if u['i']==v['i'] and u['h']==v['h']])
with Pool(12) as pool:
 for a,b in zip(pool.map(task,jobs),truth):
  assert len(b)==3
  for u,v in zip(a,b):
   assert all(str(u[k])==v[k] for k in v)
print(len(jobs)*3,'matched')

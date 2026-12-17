from morphlab.p42extra import *
from morphlab.p42brake import execute as brake
def check(job):
 v,o=job;name=v['name'];r=int(v['rep']);m=model(name,o)
 rng=np.random.default_rng([423,r,o['i'],shapes.index(o['shape'])])
 p=next(p for p in paths(m,o,rng) if p[3][2]==int(v['k']))
 pp,ch,err=refine(m,o,p);assert ch==float(v['change']) and err==float(v['residual'])
 return dict(name=name,rep=r,h=o['shape'],i=o['i'],**brake(m,o,pp,4))
if __name__=='__main__':
 jobs=[]
 for r in (1,2,3):
  O=json.load(open(f'results/p42/b50_{r}.json'))
  for v in csv.DictReader(open(out/f'two{r}.csv')):
   if int(v['k'])>=0:jobs.append((v,next(o for o in O if o['shape']==v['h'] and o['i']==int(v['i']))))
 with Pool(22) as pool:z=pool.map(check,jobs)
 with open(out/'combo.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=z[0]);w.writeheader();w.writerows(z)
 print(len(z))

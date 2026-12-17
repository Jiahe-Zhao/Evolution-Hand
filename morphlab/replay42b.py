from morphlab.p42eval import task2
from morphlab.p42search import task,out,Pool,json,csv
from morphlab.p42brake import bt
from morphlab.p42extra import more
def replay(arg):
 obs,expected,extra=arg;item=task(obs);rows=task2(item)+bt(item)
 assert len(rows)==len(expected)
 for v,q in zip(rows,expected):assert all(str(v[k])==q[k] for k in q)
 if extra:
  v=more(obs);assert all(str(v[k])==extra[k] for k in v)
 return len(rows),int(bool(extra))
if __name__=='__main__':
 a=[]
 for r in (1,2,3):
  O=json.load(open(f'results/p42/b50_{r}.json'))
  E=list(csv.DictReader(open(out/f'two{r}.csv')))
  for i in range(0,200,10):
   x=list(csv.DictReader(open(out/f'res{r}_{i}.csv')))+list(csv.DictReader(open(out/f'brake{r}_{i}.csv')))
   for f in [2,3+i//10%4]:
    n=f'H{f}{1+(i//10+r)%4}';o=O[i+(r+i//10)%10]
    match=lambda v:v['name']==n and v['h']==o['shape'] and int(v['i'])==o['i']
    a.append(((n,r,o),list(filter(match,x)),next(filter(match,E),None)))
 with Pool(16) as p:
  v=p.map(replay,a)
 print('matched',len(v),sum(q[0] for q in v),sum(q[1] for q in v))

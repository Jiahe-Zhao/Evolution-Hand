from pathlib import Path
from collections import Counter,defaultdict
import csv,itertools,json
import numpy as np
T=(4,5,6);R=range(1,11)
def read(n):
 with open(n+'.csv') as f:a=list(csv.DictReader(f))
 for v in a:
  for k,x in v.items():
   if x and k not in ('name','a','b','h','shape','side','mask','role','metric','method','E','R','parameter','kind','origin','leader','contrast','objective'):
    v[k]=float(x)
 return a
def put(n,a):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
def rows(r,k):return json.load(open(f's{r}_{k}.json'))['rows']
def raw(r,k):return read(f's{r}_{k}raw')
def arc(r,k):return read(f'archive{r}_{k}')
def stats(v):
 x=np.asarray(v);assert x.size==10 and np.isfinite(x).all()
 m=x.mean();w=2.262157163*x.std(ddof=1)/np.sqrt(10)
 signs=np.array(list(itertools.product([-1,1],repeat=10)))
 return dict(delta=m,lo=m-w,hi=m+w,pos=int(sum(x>1e-9)),neg=int(sum(x< -1e-9)),p=np.mean(np.abs(signs@x)>=abs(x.sum())-1e-9),**{f'r{i}':x[i-1] for i in R})
def win(a):return max(a,key=lambda z:(z['all9'],z['stable'],-z['work'],-z['slip']))
H=['sphere','cylinder','box','rock']

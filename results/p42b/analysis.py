from pathlib import Path
import csv,numpy as np,itertools,sys
def load(p):
 with open(p) as f:return list(csv.DictReader(f))
def put(name,a):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
def id4(v):return int(v['rep']),v['h'],int(v['i']),v['name']
base={id4(v)+(int(v['mode']),):v for r in range(1,4) for v in load(f'../p42/b50_{r}.csv') if v['mode']!='1'}
D={};names=[f'H{i}{j}' for i in range(2,7) for j in range(1,5)]
for p in sorted(Path('.').glob('res*_*.csv')):
 for v in load(p):
  n,c=int(v['budget']),int(v['mode']);key=id4(v)+(n,c)
  assert key not in D;D[key]=v
  assert v['valid']=='1' and v['chosen'] and int(v['chosen'])<n and v['all9']==str(int(v['mask']=='111111111'))<=v['stable']
  if v['stable']=='1':assert float(v['depth'])<=.8 and float(v['slip'])<=10 and float(v['drift'])<=1 and int(v['contact'])>=90 and v['stop']=='1199'
  if n==12 and c in (2,3):
   b=base[id4(v)+(c,)]
   assert all(v[k]==b[k] for k in b),(key,v,b)
  if c>10:assert float(v['residual'])<=1e-7 and 0<float(v['change'])<=.45 and v['name'][1]=='2'
keys=sorted(k[:-2] for k in D if k[-2:]==(12,2))
print(len(keys),len(D),'refined',sum(k[-1]==12 for k in D))
N=(12,48,192)
for key in keys:
 a=[D[key+(n,2)] for n in N]
 assert [int(v['solutions']) for v in a]==sorted(int(v['solutions']) for v in a)
 for n in N:
  assert len({D[key+(n,c)]['chosen'] for c in (2,3,4)})==1
  assert (key+(n,12) in D)==(key+(n,14) in D)
def vec(v):return [int(v['feasible']),int(v['stable']),int(v['all9']),int(float(v['depth'])>.8),int(float(v['slip'])>10),int(v['updates'])>0]
def arr(c,n):return np.array([vec(D.get(k+(n,c),D[k+(n,c%10)])) for k in keys])
X={(n,c):arr(c,n) for n in N for c in (2,3,4,12,14)}
out=[]
for label in ['all','F2','F3','F4','F5','F6','sphere','box','rock','cylinder',*names,'R1','R2','R3']:
 mask=np.array([label in ('all',k[1],k[3],'F'+k[3][1],'R'+str(k[0])) for k in keys])
 for (n,c),v in X.items():
  a=v[mask]
  row=dict(group=label,budget=n,mode=c,N=len(a),**dict(zip(['static','stable','pass9','depth','slip','feedback'],a.sum(0))))
  out.append(row)
  if label=='all' and c<10 or label=='F2' and c in (2,12):print(label,n,c,*a.sum(0))
put('summary',out)
if 'full' not in sys.argv:sys.exit()
assert len(keys)==12000 and all([k[-1] for k in keys[i:i+20]]==names for i in range(0,12000,20))
rng=np.random.default_rng(425);idx=rng.integers(50,size=(3000,12,50));pairs=[]
for a,b in [((n,c),(12,c)) for n in (48,192) for c in (2,3,4,14)]+[((192,2),(48,2))]+[((n,4),(n,3)) for n in N]+[((n,14),(n,12)) for n in N]+[((n,12),(n,2)) for n in N]:
 for i,metric in enumerate(['static','hold','pass9','depth','slip']):
  d=(X[a][:,i]-X[b][:,i]).reshape(12,50,20)
  if a[1]==12:d=d[:,:,:4]
  v=d.mean(2)[np.arange(12)[None,:,None],idx].mean((1,2))*100
  pairs.append(dict(new=f'{a[0]}-{a[1]}',old=f'{b[0]}-{b[1]}',metric=metric,win=int((d>0).sum()),loss=int((d<0).sum()),delta=d.mean()*100,lo=np.percentile(v,2.5),hi=np.percentile(v,97.5)))
put('pairs',pairs)
extra={id4(v):v for r in (1,2,3) for v in load(f'two{r}.csv')}
assert len(extra)==2400
more=[];S=[]
for n in N:
 for k,v in extra.items():
  j=int(v['k']);use=0<=j<n
  assert 0<=int(v['attempts'])<=20 and float(v['residual'])<=1e-7 and float(v['change'])<=.45
  for c in (2,3,4):
   old=D[k+(n,c)]
   if use:
    hold=int(v[f'stable{c}']);passed=int(v[f'all9{c}']);depth=int(float(v[f'depth{c}'])>.8);slip=int(float(v[f'slip{c}'])>10)
    assert 0<=passed<=hold<=1 and (not hold or not (depth or slip))
   else:_,hold,passed,depth,slip,_=vec(old)
   more.append(dict(rep=k[0],h=k[1],i=k[2],name=k[3],budget=n,mode=c,repaired=int(use),old_hold=int(old['stable']),old_pass=int(old['all9']),hold=hold,pass9=passed,depth=depth,slip=slip))
 for c in (2,3,4):
  g=[v for v in more if v['budget']==n and v['mode']==c]
  S.append(dict(n=n,c=c,**{f:sum(v[f] for v in g) for f in ['repaired','old_hold','old_pass','hold','pass9','depth','slip']},fixed_hold=sum(v['hold'] for v in g if v['repaired']),fixed_pass=sum(v['pass9'] for v in g if v['repaired'])))
put('repaired',more);put('two_summary',S)

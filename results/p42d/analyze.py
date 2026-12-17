from pathlib import Path
import csv,numpy as np,sys
reps=[44] if "confirm" in sys.argv else [41,42,43]
prefix="confirm_" if reps==[44] else ""
from collections import defaultdict
def save(name,rows):
 with open(prefix+name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
hands=['H21','H32','H44','H54','H63','H64']
shapes=['box','cylinder','rock','sphere']
methods=['B12','B48','B192','B384','archive','screen','both']
P=defaultdict(dict)
for path in sorted(Path('.').glob('run*_*.csv')):
 for v in csv.DictReader(open(path)):
  k=int(v['r']),v['h'],int(v['i']),v['name'];cid=int(v['cid'])
  if k[0] not in reps:continue
  assert cid not in P[k] and v['valid']=='1'
  P[k][cid]=v
  assert int(v['chosen'])==cid%384 and int(v['all9'])==int(v['mask']=='111111111')<=int(v['stable'])
  assert int(v['stable'])==int(int(v['stop'])==1199 and float(v['depth'])<=.8 and float(v['slip'])<=10 and float(v['drift'])<=1 and int(v['contact'])>=90)
  assert int(v['earlyfail'])==int(int(v['stop'])<820)
keys=sorted(P)
assert keys==[(r,h,i,n) for r in reps for h in shapes for i in range(25) for n in hands]
methods+=["guard","guard384"]
out=[]
for k in keys:
 rows=P[k];v=next(iter(rows.values()))
 chosen={j:int(v[j]) for j in methods[:-2]}
 assert all(all(int(x[j])==chosen[j] for j in methods[:-2]) for x in rows.values())
 for n in (12,48,192,384):assert chosen['B'+str(n)]%384<n
 arc=list(dict.fromkeys(chosen[j] for j in ['B192','B48','B12']))
 short=[i for i,x in rows.items() if x['short']=='1']
 assert set(arc)<=set(short) and max(i%384 for i in short)<192
 for j,pool in [('archive',arc),('screen',short),('both',list(rows))]:
  assert chosen[j]==min(pool,key=lambda i:float(rows[i]['risk']))
 base=chosen['B192']
 for j,l in [('guard','screen'),('guard384','both')]:
  chosen[j]=chosen[l] if int(rows[base]['earlyfail']) else base
  if j in v:assert chosen[j]==int(v[j])
 a=dict(rep=k[0],shape=k[1],i=k[2],hand=k[3],pool=len(short))
 for j,c in chosen.items():
  a[j+'_id']=c
  for m in ('stable','all9'):a[j+'_'+m]=int(rows[c][m])
 for j,pool in [('arc',arc),('pool',short),('union',rows)]:
  a[j+'_max']=max(int(rows[i]['all9']) for i in pool)
 out.append(a)
save('cases',out)
def col(j):return np.array([v[j] for v in out])
groups={'all':np.ones(len(keys),bool),**{h:np.array([h in k for k in keys]) for h in hands+shapes},**{str(r):np.array([k[0]==r for k in keys]) for r in reps}}
summary=[];pair=[]
W=np.random.default_rng(42384).multinomial(25,[.04]*25,(5000,len(reps)*4)).reshape(5000,-1)
for g,ix in groups.items():
 for j in methods:
  y=col(j+'_all9');s=col(j+'_stable')
  summary.append(dict(group=g,method=j,N=ix.sum(),hold=s[ix].sum(),pass9=y[ix].sum(),arc=col('arc_max')[ix].sum(),pool=col('pool_max')[ix].sum(),union=col('union_max')[ix].sum()))
 for j,l in [('guard','B192'),('guard','B384'),('guard','screen'),('guard384','guard'),('screen','B192'),('B384','B192'),('screen','B384'),('archive','B192'),('screen','archive'),('both','screen'),('both','B384'),('B192','B48')]:
  for m in ['all9','stable']:
   a,b=col(j+'_'+m),col(l+'_'+m);d=(a-b)*ix
   boot=W@d.reshape(-1,6).sum(1)*100/ix.sum()
   lo,hi=np.percentile(boot,[2.5,97.5])
   pair.append(dict(group=g,new=j,old=l,metric=m,win=(d>0).sum(),loss=(d<0).sum(),retained=(a*b*ix).sum(),delta=d.sum()*100/ix.sum(),low=lo,high=hi))
save('summary',summary);save('paired',pair)
print('candidates',sum(map(len,P.values())),col('pool').sum())
for row in summary:
 if row['group']=='all':print(*row.values())
for p in pair:
 if p['group']=='all':print(*p.values())
a,b,c,e=[col(j+'_all9') for j in ('B192','B384','screen','B48')]
print('old passes lost by 192, recovered by screen',sum(e*(1-a)),sum(e*(1-a)*c))
print('screen-only,384-only,overlap newly won',sum(c*(1-b)*(1-a)),sum(b*(1-c)*(1-a)),sum(b*c*(1-a)))

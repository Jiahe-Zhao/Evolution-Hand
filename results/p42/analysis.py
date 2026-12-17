import csv,json,numpy as np
from collections import Counter
from itertools import product
names=[f'H{f}{s}' for f in range(2,7) for s in range(1,5)]
shapes=['sphere','cylinder','box','rock']
def dump(file,data):
 with open(file+'.csv','w') as fp:
  w=csv.DictWriter(fp,fieldnames=data[0]);w.writeheader();w.writerows(data)
raw=[];cases=set()
for r in range(1,4):
 bank=json.load(open(f'b50_{r}.json'));assert len(bank)==200
 for o in bank:
  assert o['seed']==42000+r
  cases.add(tuple(o['pos']+[o['mass'],o['mu']]))
 for v in csv.DictReader(open(f'b50_{r}.csv')):
  assert int(v['rep'])==r
  for k in v:
   if k not in ('name','h','mask'):v[k]=float(v[k] or 0)
  assert v['all9']==(v['mask']=='111111111') and v['all9']<=v['stable']<=v['valid']
  if v['stable']:assert v['contact']>=90 and v['slip']<=10 and v['depth']<=.8 and v['drift']<=1 and v['stop']==1199
  raw.append(v)
assert len(cases)==600 and len(raw)==36000
D={(v['rep'],v['h'],v['i'],v['name'],v['mode']):v for v in raw}
keys=list(product(range(1,4),shapes,range(50),names))
for k in keys:
 a,b,c=[D[k+(i,)] for i in (1,2,3)]
 assert a['chosen'] in (-1,0) and a['feasible']==b['feasible']==c['feasible'] and b['chosen']==c['chosen'] and b['balanced']==c['balanced'] and not a['updates'] and not b['updates']
def report(label,z,c):
 def count(k):return int(sum(v[k] for v in z))
 return dict(group=label,mode=c,n=len(z),valid=count('valid'),C0=count('feasible'),balanced=count('balanced'),hold=count('stable'),all9=count('all9'),over=sum(v['depth']>.8 for v in z),slip=sum(v['slip']>10 for v in z),feedback=sum(v['updates']>0 for v in z),hold_balanced=sum(int(v['stable']*v['balanced']) for v in z),pass_balanced=sum(int(v['all9']*v['balanced']) for v in z))
out=[]
for label in ['all',*names,*shapes,'F2','F3','F4','F5','F6','S1','S2','S3','S4','R1','R2','R3']:
 for c in (1,2,3):
  z=[v for v in raw if v['mode']==c and label in ['all',v['name'],v['h'],'F'+v['name'][1],'S'+v['name'][2],'R'+str(int(v['rep']))]]
  out.append(report(label,z,c))
  if label=='all':print(out[-1])
dump('summary',out)
rng=np.random.default_rng(421);idx=rng.integers(50,size=(3000,12,50));comp=[]
for metric in ['stable','all9']:
 for a,b in [(2,1),(3,2),(3,1)]:
  x=np.array([D[k+(a,)][metric]-D[k+(b,)][metric] for k in keys]).reshape(12,50,20)
  y=x.mean(2)[np.arange(12)[None,:,None],idx].mean((1,2))*100
  q=dict(metric=metric,contrast=f'C{a}-C{b}',wins=int((x>0).sum()),losses=int((x<0).sum()),delta=x.mean()*100,lo=np.percentile(y,2.5),hi=np.percentile(y,97.5))
  comp.append(q);print(metric,a,b,*[round(q[k],3) for k in ['delta','lo','hi']])
dump('pairs',comp)
effects=[]
for metric in ['stable','all9']:
 x=np.array([[D[k+(c,)][metric] for c in (1,2,3)] for k in keys]).reshape(12,50,5,4,3)
 for label,y in [('F6-F2',x[:,:,4,:,:].mean(2)-x[:,:,0,:,:].mean(2)),('S4-S1',x[:,:,:,3,:].mean(2)-x[:,:,:,0,:].mean(2))]:
  for method,w in zip(['C1','C2','C3','C2-C1','C3-C2'],[y[:,:,0],y[:,:,1],y[:,:,2],y[:,:,1]-y[:,:,0],y[:,:,2]-y[:,:,1]]):
   v=w[np.arange(12)[None,:,None],idx].mean((1,2))*100
   effects.append(dict(metric=metric,contrast=label,method=method,delta=w.mean()*100,lo=np.percentile(v,2.5),hi=np.percentile(v,97.5)))
dump('effects',effects)

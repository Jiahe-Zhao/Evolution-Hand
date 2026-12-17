import numpy as np,csv,sys,math
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '../p42b')
def read(p):
 with p.open() as f:yield from csv.DictReader(f)
def key(v):return (int(v['rep']),v['h'],int(v['i']),v['name'])
def save(name,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
N=[12,48,192];hands=['H%d%d'%(f,s) for f in range(2,7) for s in range(1,5)]
J={key(v):v for v in read(root/'combo.csv')}
assert len(J)==345 and all(k[-1][1]=='2' for k in J)
D={}
for pat in ['res*_*.csv','brake*_*.csv']:
 for p in root.glob(pat):
  for v in read(p):
   c=int(v['mode'])
   if c not in (2,5):continue
   k=key(v)+(int(v['budget']),c)
   assert k not in D
   D[k]=v
keys=sorted({k[:4] for k in D})
assert len(keys)==12000 and len(D)==72000 and J.keys()<=set(keys)
assert [k[-1] for k in keys]==hands*600
assert len({k[:3] for k in keys})==600 and len(set(k[:2] for k in keys))==12 and all(keys[i][:2]==keys[i+999][:2] for i in range(0,12000,1000))
metrics=['static','hold','all9']
def vector(v,n):
 assert v['valid']=='1' and 0<=int(v['chosen'])<n and v['all9']==str(int(v['mask']=='111111111'))<=v['stable']
 if v['stable']=='1':assert float(v['depth'])<=.8 and float(v['slip'])<=10 and float(v['drift'])<=1 and int(v['contact'])>=90 and v['stop']=='1199'
 return list(map(int,[v['feasible'],v['stable'],v['all9']]))
rng=np.random.default_rng(4203)
W=rng.multinomial(50,[.02]*50,size=(5000,12)).reshape(-1,600)/600
f,s=np.indices((5,4)).reshape(2,-1)
groups={'all':np.ones(20,bool),**{'F%d'%(j+2):f==j for j in range(5)},**{'S%d'%(j+1):s==j for j in range(4)},**{h:np.arange(20)==j for j,h in enumerate(hands)}}
rows=[];trends=[];raw=[]
for label,c in [('joint',5),('fixed5',5),('fixed2',2)]:
 X=np.array([[vector(J[k] if label=='joint' and k in J and int(J[k]['chosen'])<n else D[k+(n,c)],n) for k in keys] for n in N]).reshape(3,600,20,3)
 if label=='joint':
  assert X.sum((1,2)).tolist()==[[4332,1333,504],[5201,1864,673],[5805,2270,816]]
 for i,k in enumerate(keys):
  raw.append(dict(system=label,rep=k[0],shape=k[1],case=k[2],hand=k[3],**{m+str(n):X[j,i//20,i%20,t] for t,m in enumerate(metrics) for j,n in enumerate(N)}))
 for a,b in [(0,2),(0,1),(1,2)]:
  for t,m in enumerate(metrics):
   A,B=X[[a,b],:,:,t];delta=B-A
   boot=W@delta*100
   family=[]
   for g,mask in groups.items():
    u=delta[:,mask];win=int((u>0).sum());loss=int((u<0).sum())
    lo,hi=np.percentile(boot[:,mask].mean(1),[2.5,97.5])
    row=dict(system=label,metric=m,start=N[a],end=N[b],group=g,n=u.size,before=A[:,mask].sum(),after=B[:,mask].sum(),win=win,loss=loss,pp=u.mean()*100,low=lo,high=hi,holm='',union3=X[:,:,mask,t].max(0).sum(),**{'rep%d'%(r+1):z.mean()*100 for r,z in enumerate(np.split(u,3))})
    if g.startswith('H'):
     p=min(1,2*sum(math.comb(win+loss,j) for j in range(min(win,loss)+1))/2**(win+loss))
     family.append((p,row))
    rows.append(row)
   adj=0
   for j,(p,row) in enumerate(sorted(family,key=lambda x:x[0])):
    adj=min(1,max(adj,p*(20-j)));row['holm']=adj
   for name,z in [('finger',f),('segment',s),('interaction',(f-f.mean())*(s-s.mean()))]:
    weights=(z-z.mean())/sum((z-z.mean())**2)
    lo,hi=np.percentile(boot@weights,[2.5,97.5])
    trends.append(dict(system=label,metric=m,start=N[a],end=N[b],axis=name,pp=delta.mean(0)@weights*100,low=lo,high=hi))
save('paired',rows);save('trend',trends);save('cases',raw)
Y=np.array([[v['all9'+str(n)] for n in N] for v in raw[:12000]]).reshape(600,20,3)
relative=[]
for axis,z in [('F',f),('S',s)]:
 G=np.stack([Y[:,z==i,:].mean(1) for i in np.unique(z)],axis=1)
 R=np.vstack([np.full((1,600),1/600),W])@G.reshape(600,-1)
 R=R.reshape(len(R),-1,3)
 for j in (0,1):
  gap=100*(1-R[:,:,j]/R[:,:,2])
  x=np.arange(gap.shape[1]);x=x-x.mean()
  for g,y in [(axis+str(i+(2 if axis=='F' else 1)),a) for i,a in enumerate(gap.T)]+[(axis+'Slope',gap@x/(x@x))]:
   lo,hi=np.percentile(y[1:],[2.5,97.5])
   relative.append(dict(group=g,start=N[j],relative_gap_pct=y[0],low=lo,high=hi))
save('relative',relative)
print('H63 minus H64',np.percentile(W@((Y[:,18,2]-Y[:,18,0])-(Y[:,19,2]-Y[:,19,0]))*100,[2.5,97.5]))
print('shape',[(h,Y[[k[1]==h for k in keys[::20]]].sum((0,1))) for h in sorted(set(k[1] for k in keys))])

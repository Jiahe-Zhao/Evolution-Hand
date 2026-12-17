import csv,numpy as np
from pathlib import Path
p=Path('results');o=p/'overview/elite';o.mkdir(exist_ok=True)
def read(f):return list(csv.DictReader(open(p/(f+'.csv'))))
def save(f,h,a):
 with open(o/(f+'.csv'),'w') as z:
  w=csv.writer(z);w.writerow(h);w.writerows(a)
r=[t for t in read('overview/matrix') if t['name']!='H00'];N=[t['name'] for t in r];assert len(set(N))==len(N)==90
g=list(r[0])[1:9];d=list(r[0])[9:16]
def hits(a,k='name',v='passed'):
 z=[[int(t[v]) for t in a if t[k]==n] for n in N]
 print(set(map(len,z)));assert len(set(map(len,z)))==1
 return list(map(sum,z))
u={t['name']:t for t in read('inhand/final/byhand')}
S=np.array([hits([t for t in read('rank90/trials') if t['mode']!='old'],'hand','pass'),hits(read('pfit/adjusted')),hits(read('pinch/all')+read('pinch/repeat')),[int(t['hits050']) for t in r],[sum(int(u[n][k+'_pass'])/max(1,int(u[n][k+'_runs'])) for k in ['in','out','turn','swap','flip'])/5 for n in N],hits(read('independence/search')),hits(read('inhand/forcep2/search'))]).T
A=np.array([[float(t[k]) for k in d] for t in r]);G=np.array([[float(t[k]) for k in g] for t in r])
B=np.c_[A,G];Z=(G-G.mean(0))/G.std(0)
save('scores',['name',*d,*['tie_'+k for k in d]],[[n,*a,*s] for n,a,s in zip(N,A,S)])
save('population',d+g,[B.mean(0)])
for mode in ['refined','coverage']:
 W=[];meta=[]
 for j,k in enumerate(d):
  v=[(a,b if mode=='refined' else 0) for a,b in zip(A[:,j],S[:,j])]
  cut=sorted(v,reverse=True)[17];above=sum(x>cut for x in v);cnt=v.count(cut)
  w=np.array([1 if x>cut else (18-above)/cnt if x==cut else 0 for x in v]);assert np.isclose(w.sum(),18)
  W.append(w);meta.append([k,*cut,above,cnt,sum(w==1),sum(w>0)])
 W=np.array(W)
 save(mode+'_weights',['name',*d],[[n,*w] for n,w in zip(N,W.T)])
 save(mode+'_threshold',['group','coverage','secondary','above','tied','full','included'],meta)
 for h,m,cols in [('means',W@B/18,d+g),('delta',np.c_[100*(W@A/18-A.mean(0)),W@Z/18],d+g)]:
  save(mode+'_'+h,['group',*cols],[[k,*a] for k,a in zip(d,m)])
  if h=='delta' and mode=='refined':
   for k,x,y in zip(d,m,meta):print(k,x[:7].round(1),g[np.argmax(abs(x[7:]))],round(x[7:][np.argmax(abs(x[7:]))],2),y[-2:])

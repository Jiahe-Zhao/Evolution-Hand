import csv,numpy as np
from pathlib import Path
from scipy.stats import rankdata,false_discovery_control,hypergeom
p=Path('results');o=p/'overview';o.mkdir(exist_ok=True)
def read(f):return list(csv.DictReader(open(p/(f+'.csv'))))
def save(f,h,a):
 with open(o/(f+'.csv'),'w') as z:
  w=csv.writer(z);w.writerow(h);w.writerows(a)
def idx(f):return {r['name']:r for r in read(f)}
b=idx('inhand/budget/byhand');names=sorted(b)+['H00'];assert len(b)==90
g='thumb fingers width radius ratio mount angle lateral'.split()
d='opp wrap pinch resist inhand independent force'.split()
a=[r for r in read('rank90/trials') if r['mode']!='old']
w=read('pfit/adjusted')+[r for r in read('pfit/pilot') if r['name']=='H00']
t=read('pinch/all')+read('pinch/repeat');l=read('load/limits')
u,v,f=map(idx,['inhand/final/byhand','independence/byhand','inhand/forcep2/summary'])
rows=[];raw=[]
for n in names:
 def cov(data,key,field,num):
  z=[r for r in data if r.get('name',r.get('hand'))==n]
  assert len(set(map(key,z)))==num,(n,len(z))
  return len({key(r) for r in z if int(r[field])})
 L=[r for r in l if r['name']==n]
 def test(s):return sum(int(r[k]) for r in L for k in r if k.startswith('test'+s))
 R=[cov(a,lambda r:r['finger'],'pass',4),cov(w,lambda r:(r['shape'],r['mm']),'passed',6),cov(t,lambda r:r['mode'],'passed',4),test('025'),sum(int(y)>0 for k,y in u[n].items() if k.endswith('_pass')),int(v[n]['total']),int(f[n]['total'])]
 raw.append(R)
 rows.append([len(L),test('025')/(5*len(L)) if L else '',test('050'),sum(int(y)==0 for k,y in u[n].items() if k.endswith('_runs')),b.get(n,{}).get('pass150','')])
X=np.array(raw)/[4,6,4,30,5,3,3];A=X[:-1];G=np.array([[float(b[n][k]) for k in g] for n in names[:-1]])
print('totals',np.sum(raw[:-1],0),(A==1).sum(0),sum(r[0] for r in rows[:-1]),'ref',raw[-1])
def pareto(x):return np.array([not ((x>=r).all(1)&(x>r).any(1)).any() for r in x])
D=np.delete(A,3,1);B=A.copy();B[:,3]=np.array(rows[:-1])[:,2].astype(float)/30
P,Q,T=map(pareto,[A,D,B])
print('front',P.sum(),Q.sum(),T.sum(),(P&Q&T).sum())
save('matrix',['name',*g,*d,'mean','front','front_no_load','front_050',*['n_'+k for k in d],'eligible','conditional','hits050','no_start','disc150'],[[n,*(G[i] if i<90 else ['']*8),*X[i],X[i].mean(),*([int(h[i]) for h in (P,Q,T)] if i<90 else ['']*3),*raw[i],*rows[i]] for i,n in enumerate(names)])
for i in np.argsort(-A.mean(1))[:8].tolist()+[names.index(n) for n in ['S072','S027','S095','S105']]:
 print(names[i],raw[i],round(A[i].mean(),4),P[i],Q[i],T[i],rows[i])
def corr(x,y,m,h,joint=False):
 rng=np.random.default_rng(42)
 def norm(x):
  z=rankdata(x,axis=0);z-=z.mean(0);return z/np.linalg.norm(z,axis=0)
 x,y=map(norm,[x,y]);r=x.T@y;c=0
 for _ in range(20000):c=c+(abs(x.T@y[rng.permutation(len(y))])>=abs(r)-1e-12)
 ix=np.triu_indices(len(m),1) if joint else np.where(np.ones_like(r))
 pv=(c[ix]+1)/20001;qs=false_discovery_control(pv)
 out=sorted([[m[i],h[j],r[i,j],pp,q] for i,j,pp,q in zip(*ix,pv,qs)],key=lambda z:-abs(z[2]))
 print([(i,j,round(rr,3),round(q,4)) for i,j,rr,pp,q in out if q<.05 or (i,j,rr,pp,q)==tuple(out[0])])
 save('trade' if joint else 'genes' if len(h)==7 else 'conditional',['x','y','rho','p','q'],out)
corr(G,A,g,d);corr(A,A,d,d,True)
ok=[i for i,r in enumerate(rows[:-1]) if r[0]]
corr(np.c_[G,A][ok],np.array([[rows[i][1]] for i in ok]),g+d,['conditional'])
print('disc',[(names[i],raw[i][5]) for i in range(90) if int(rows[i][-1])],hypergeom.pmf(0,90,17,5))

if __name__ == "__main__":
 import morphlab.elite

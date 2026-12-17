from scipy.stats import rankdata
import csv,numpy as np
from pathlib import Path
root=Path('results/inhand/shape')
d=list(csv.DictReader(open('results/inhand/budget/byhand.csv')))
v=[r for r in d if r['status']=='verified']
keys='thumb fingers width radius ratio mount angle lateral'.split()
rng=np.random.default_rng(27)
def arr(a,k):return np.array([float(r[k]) for r in a])
def calc(a,k,ctrl):
 X=rankdata(np.stack([arr(a,t) for t in keys],1),axis=0);y=rankdata(arr(a,k))
 C=np.stack([np.ones(len(a))]+[rankdata(arr(a,c)) for c in ctrl],1)
 M=np.eye(len(a))-C@np.linalg.pinv(C)
 A=M@X;A/=np.linalg.norm(A,axis=0)
 b=M@y;b/=np.linalg.norm(b)
 return A,b,M
rows=[]
for label,a,k,ctrl in [('first',d,'swap_starts',[]),('90deg',d,'pass90',[]),('150deg',d,'pass150',[]),('tilt',v,'tilt',[]),('loss',v,'loss_pct',['tilt']),('force',v,'peak_N',['tilt','ms'])]:
 if label=='first':a=[dict(r,swap_starts=int(float(r['swap_starts'])>0)) for r in d]
 A,b,M=calc(a,k,ctrl);r=A.T@b
 B=np.take(b,rng.random((19999,len(a))).argsort(1))@M
 B/=np.linalg.norm(B,axis=1)[:,None];p=(1+(abs(B@A)>=abs(r)-1e-10).sum(0))/20000
 sub=[q for q in a if q['name'] not in ['S005','S105','S109']]
 X,y,_=calc(sub,k,ctrl);s=X.T@y
 for i,t in enumerate(keys):rows.append([label,t,len(a),r[i],p[i],s[i]])
 print(label,np.round(r,2),np.round(p,4),np.round(s,2))
for i,row in enumerate(sorted(rows,key=lambda x:x[4])):row.append(min(1,min(48*z[4]/(j+1) for j,z in enumerate(sorted(rows,key=lambda x:x[4])) if j>=i)))
with open(root/'associations.csv','w') as f:
 w=csv.writer(f);w.writerow(['outcome','parameter','n','rho','p_perm','rho_excluding_development','q_BH']);w.writerows(rows)
print('lowest q',min(r[-1] for r in rows))
for t in keys:
 print(t,[(len(g),sum(int(r['pass90']) for r in g),sum(int(r['pass150']) for r in g),sum(float(r['swap_starts'])>0 for r in g)) for g in np.array_split(sorted(d,key=lambda x:float(x[t])),3)])

import numpy as np,json,csv,sys
from pathlib import Path
out=Path('results/p3')
def archive(tag,t):
 return [r for i in range(1,t+1) for r in json.load(open(out/(('G' if i==1 else tag)+f'{i:02}.json')))]
def front(X):
 keep=np.ones(len(X),bool)
 for i in range(len(X)):
  if keep[i]:
   keep[keep]=~np.all(X[keep]<=X[i],1);keep[i]=True
 return X[keep]
def hv(X):
 if not len(X):return 0
 if X.shape[1]==1:return X.max()
 if X.shape[1]==2:
  x,y=X[np.argsort(X[:,0])].T
  return np.diff(np.r_[0,x])@np.maximum.accumulate(y[::-1])[::-1]
 k=min(range(X.shape[1]),key=lambda i:len(np.unique(X[:,i])))
 x=X[:,k];U=np.unique(x);Y=np.delete(X,k,axis=1)
 return sum((u-l)*hv(Y[x>=u]) for l,u in zip(np.r_[0,U],U))
def summary(rs):
 v=[r for r in rs if r['valid']];X=np.array([r['score'] for r in v]);F=front(X)
 return dict(valid=len(v),nd=len(F),hv=hv(F),hv3=hv(F[:,:3]),balanced=max(quality(r) for r in v))
def quality(r):
 return np.prod(np.array(r['score'][:3])+.05)**(1/3)-.05
def select(tag):
 allrows=archive(tag,20);v=[r for r in allrows if r['valid']]
 assert len(allrows)==1280 and len({tuple(np.round(r['g'],8)) for r in allrows})==1280
 F=set(map(tuple,front(np.array([r['score'] for r in v]))))
 chosen=[]
 for j,label in enumerate(['balance','compact','wrap','pinch']):
  def merit(r):
   u=r['score'];b=quality(r)
   return [b,.55*b+.45*min(1,u[3]*2),.7*u[1]+.3*b,.7*u[0]+.3*b][j]
  for r in sorted(v,key=merit,reverse=True):
   if tuple(r['score']) not in F:continue
   if all(np.linalg.norm((np.array(r['g'])-a['g'])/[.55,.55,.55,.50,.40,20,50,30])>=.16 for a in chosen):
    chosen.append(dict(r,name='P3'+tag+str(j),role=label));break
 assert len(chosen)==4
 (out/(tag+'pick.json')).write_text(json.dumps(chosen,indent=1))
 print([(r['id'],r['role'],np.round(r['score'],3)) for r in chosen])
def report():
 assert abs(hv(np.array([[1,.5,.5,.5],[.5,1,.5,.5]]))-.1875)<1e-10
 rows=[]
 for tag in 'GR':
  for i in range(1,21):rows.append(dict(tag=tag,gen=i,**summary(archive(tag,i))))
  print(rows[-1])
 with open(out/'progress.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 picks=sum([json.load(open(out/(t+'pick.json'))) for t in 'GR'],[])
 (out/'picks.json').write_text(json.dumps(picks,indent=1))
 with open(out/'candidates.csv','w') as f:
  w=csv.writer(f);w.writerow('id thumb fingers width radius ratio mount_mm angle_deg lateral_deg valid reason pinch wrap independence space volume_cm3'.split())
  for r in archive('G',20)+archive('R',20)[64:]:
   w.writerow([r['id'],*r['g'],int(r['valid']),r.get('reason',''),*r['score'],r.get('vol','')])
 if True:
  a,b=[[r for r in archive(t,20) if r['valid']] for t in 'GR'];l=min(len(a),len(b))
  print('equal valid',l,summary(a[:l]),summary(b[:l]))
if __name__=='__main__':
 if sys.argv[1] in ['G','R']:select(sys.argv[1])
 else:report()

from morphlab.pinch import *
from scipy.stats import rankdata,spearmanr
a=list(csv.DictReader(open(dest/'rank.csv')))
a=[r for r in a if r['tuned']=='0']
b={f"S{int(r['id']):03}":r for r in csv.DictReader(open('results/stress128/results.csv'))}
params='thumb fingers width radius ratio mount angle lateral'.split()
targets=['opposition','wrap',*modes,'total']
M=rankdata([[float(b[r['name']][k]) for k in params] for r in a],axis=0)
Y=rankdata([[float(r[k]) for k in targets] for r in a],axis=0)
def residual(y,X):
 X=np.c_[np.ones(len(y)),X];return y-X@np.linalg.lstsq(X,y,rcond=None)[0]
with open(dest/'shape.csv','w') as f:
 w=csv.writer(f);w.writerow(['metric','param',*targets])
 for i,k in enumerate(params):
  U=np.delete(M,i,axis=1)
  for method,y,x in [('simple',Y,M[:,i]),('partial',residual(Y,U),residual(M[:,i],U))]:
   r=np.corrcoef(np.c_[x,y].T)[0,1:].round(3)
   w.writerow([method,k,*r]);print(method,k,r)
print('conditional',np.corrcoef(residual(Y,M).T)[0,-1])

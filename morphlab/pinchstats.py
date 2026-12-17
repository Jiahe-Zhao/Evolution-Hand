from morphlab.pinch import *
from scipy.stats import spearmanr,rankdata
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(path):return list(csv.DictReader(open(path)))
a=read(dest/'all.csv');b=read(dest/'repeat.csv')
wrap=read('results/pfit/finalrank.csv')
ns=[r['name'] for r in wrap];assert len(set(ns))==91
for rr,base in [(a,0),(b,100)]:
 assert len(rr)==4368 and {(r['name'],r['mode'],int(r['trial'])) for r in rr}=={(n,h,k) for n in ns for h in modes for k in range(base,base+12)}
def matrix(rr,valid=False):
 return np.array([[sum(r['name']==n and r['mode']==h and (r['reason']!='init' if valid else r['passed']=='1') for r in rr) for h in modes] for n in ns])
x=matrix(a);y=matrix(b);z=x+y;v=matrix(a+b,True)
prev=np.array([[int(r['opposition']),int(r['passed'])] for r in wrap]);sel=np.array([n not in hands for n in ns]);all90=np.array([n!='H00' for n in ns])
print('90',z[all90].sum(0),(z[all90]>0).sum(0),v[all90].sum(0),Counter((z[all90]>0).sum(1)))
print('reliability', [round(spearmanr(l[sel],r[sel]).statistic,3) for l,r in zip(x.T,y.T)])
for h in modes:print(h,Counter(r['reason'] for r in a+b if r['mode']==h and r['name']!='H00'))
rows=[[n,int(n in hands),*prev[i],sum(z[i]>0),sum(z[i]),*z[i],*v[i],*x[i],*y[i]] for i,n in enumerate(ns)]
rows.sort(key=lambda r:(-r[4],-r[5],r[0]))
for i,r in enumerate(rows):
 if i<5 or r[1]:print(i+1,r[:14])
with open(dest/'rank.csv','w') as f:
 w=csv.writer(f);w.writerow(['name','tuned','opposition','wrap','coverage','total',*modes,*[p+h for p in ['valid_','first_','repeat_'] for h in modes]]);w.writerows(rows)
labels=['Tip','Pad','Side','Tripod','Opposition','Wrap','Precision']
def comb(u):return np.c_[u,prev,u.sum(1)][sel]
X=comb(z);Y=comb(np.divide(z,v,out=np.full(z.shape,np.nan),where=v>0));Y[:,-1]=z[sel].sum(1)/v[sel].sum(1)
rng=np.random.default_rng(26);idx=rng.integers(0,len(X),(3000,len(X)))
def rho(a,b):
 a=rankdata(a,axis=-1);b=rankdata(b,axis=-1);a-=a.mean(-1,keepdims=True);b-=b.mean(-1,keepdims=True)
 return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
C=spearmanr(X).statistic
with open(dest/'correlation.csv','w') as f:
 w=csv.writer(f);w.writerow('A B rho low95 high95 first repeat conditional valid_n'.split())
 for i in range(7):
  for j in range(i+1,7):
   lo,hi=np.nanpercentile(rho(X[idx,i],X[idx,j]),[2.5,97.5]);ok=np.isfinite(Y[:,i]+Y[:,j])
   row=[labels[i],labels[j],*[round(t,3) for t in [C[i,j],lo,hi,*[rho(comb(t)[:,i],comb(t)[:,j]) for t in [x,y]],rho(Y[ok,i],Y[ok,j])]],ok.sum()]
   w.writerow(row)
   if (j<6 or i>=4):print(*row)
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.8),layout='constrained')
ax.imshow(C[:6,:6],vmin=-1,vmax=1,cmap='RdBu')
for (i,j),val in np.ndenumerate(C[:6,:6]):ax.text(j,i,f'{val:.2f}',ha='center',va='center',color='white' if abs(val)>.55 else '#1a303c')
ax.set_xticks(range(6),labels[:6],rotation=25);ax.set_yticks(range(6),labels[:6]);ax.set_title('Spearman correlation   /   87 held-out hands')
for i,n in enumerate(ns):
 bx.scatter(prev[i,1],z[i].sum(),c='#127d80' if sel[i] else '#de7328',s=38 if sel[i] else 70,alpha=.82)
 if not sel[i]:bx.annotate(n,(prev[i,1],z[i].sum()),xytext=(4,5),textcoords='offset points')
bx.set(xlabel='Palm-supported wrap / 60',ylabel='Precision / 96',title='90 variants + H00   /   orange = pilot',xlim=(-1,42));bx.grid(alpha=.16)
fig.savefig(dest/'matrix.png',dpi=160)

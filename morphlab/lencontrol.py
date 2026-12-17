from morphlab import pinch as P,palmneutral as W
from multiprocessing import Pool
from pathlib import Path
import inspect,csv
P.hands=W.hands=[]
s=inspect.getsource(P.plan).replace('.0011 if mode','.0008 if mode').replace(' refine(y);initial=', ''' refine(y)
 if any(c.dist<0 for c in d.contact):
  def clear(t):
   r=refine(t)
   gaps=np.zeros(20)
   for c in d.contact:
    a,b=sorted(c.geom)
    if b==19 and a in gs:continue
    gaps[a]=min(gaps[a],c.dist*1000-.3)
   return np.r_[r[:2],r[3:],gaps*12]
  y=least_squares(clear,y,bounds=(np.r_[lo,C-25],np.r_[hi,C+25]),diff_step=1e-5,max_nfev=35,ftol=1e-5).x
  refine(y)
 initial=''')
exec(s,vars(P))
s=inspect.getsource(W.test).replace(' for s in range(1200):',''' base=None
 for s in range(1200):''').replace('  if s>=1100:\n   prox','''  if s==679:base=cmd.copy()
  if 680<=s<1000 and policy:
   for i in range(4):
    sl=slice(i*5+2,i*5+5)
    if F[i]<.10 and (F[:4]>.10).sum()<3 and not any(19 not in c.geom and i in c.geom//4 and c.dist<-.00008 for c in d.contact):
     cmd[sl]=np.minimum(cmd[sl]+policy*np.array([1.,.8,.52]),np.minimum(base[sl]+.12,m.jnt_range[sl,1]))
    elif F[i]>2.5:cmd[sl]=.8*cmd[sl]+.2*base[sl]
  if s>=1100:
   prox''')
exec(s,vars(W))
def job(z):
 a,v=z;W.policy=v;return [v,*W.test(a)]
if __name__=='__main__':
 root=Path('results/length')
 ns=['L'+n+i for n in ['H00','S034','S105'] for i in ['01','21','00','20']]
 with Pool(22) as pool:
  with open(root/'avoid.csv','w') as f:
   w=csv.writer(f);w.writerow('name mode trial passed reason peak slip extra valid_ms minN'.split());w.writerows(pool.imap(P.run,[(n,'side',k) for n in ns for k in [*range(12),*range(100,112)]]))
  with open(root/'follow.csv','w') as f:
   w=csv.writer(f);w.writerow(['policy',*W.header]);w.writerows(pool.imap(job,[((n,h,D,k),v) for n in ns for (h,D),codes in W.bank.items() for k in codes.split() for v in [.001,.003]],chunksize=2))

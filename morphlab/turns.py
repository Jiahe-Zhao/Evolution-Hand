from morphlab.trial import *
from morphlab.inhand import start,pick
def search(arg):
 n,h,k,idx=arg
 m,d,gs=start(n,h,k)
 rng=np.random.default_rng(idx)
 v=rng.normal(size=3);v[2]*=2;v/=np.linalg.norm(v)
 a,b=run(m,d,gs,v*1.25,np.zeros(3),370,70)
 if len(a)!=440:return
 c,e=run(m,b,gs,-v*3.3,np.zeros(3),630,200)
 if len(c)!=830:return
 r=Rotation.from_quat(np.roll(c[-1,28:32],-1))*Rotation.from_quat(np.roll(a[-1,28:32],-1)).inv()
 return [n,h,k,idx,round(r.magnitude()*57.296,1),*score(c,b)]
if __name__=='__main__':
 with Pool(22) as pool:
  for r in pool.imap(search,[(n,h,pick(n,h)[0],i) for i in range(30) for n in hands for h in ['tip','pad']]):
   if r:print(*r,flush=True)

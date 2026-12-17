from morphlab.wrap import *
def poses(m,d):
 rng=np.random.default_rng(54)
 for q in rng.uniform(*m.jnt_range[20:25].T,(600,5)):
  d.qpos[20:25]=q;mj.mj_fwdPosition(m,d)
  if any(c.dist<0 and 19 not in c.geom for c in d.contact):continue
  yield q,d.geom_xpos[17:19].copy()*1000,min(mj.mj_geomDistance(m,d,g,19,.2,None)*1000 for g in range(16,19))
if __name__=='__main__':
 for n in hands:
  m,d=model(n,'cylinder',70);d.qpos[25:28]=[.075,.05,.01];p=list(poses(m,d));print(n,len(p),max(p,key=lambda x:x[2]))

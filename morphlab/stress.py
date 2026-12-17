from p41 import *
from collections import Counter
a=[]
for f in range(2,7):
 for s in range(1,5):
  name=f'H{f}{s}';m=mj.MjModel.from_xml_path(str(out/(name+'.xml')));d=mj.MjData(m);z=schema(m)
  assert m.nu==len(z['spread'])+sum(map(len,z['bend']))+len(z['thumb'])
  for j in range(m.nu):
   mj.mj_resetData(m,d);d.ctrl[j]=.02;mj.mj_step(m,d,nstep=180);assert d.qpos[j]>.016,(name,j)
  mj.mj_resetData(m,d)
  rng=np.random.default_rng(410);u=rng.random((4096,30))
  hits=Counter();depth=[]
  for row in u:
   v=np.r_[row[:m.nu-5],row[-5:]];d.qpos[:]=m.jnt_range[:,0]+v*np.ptp(m.jnt_range,axis=1);mj.mj_forward(m,d)
   pairs=set()
   for c in d.contact:
    if c.dist<0:pairs.add('/'.join(m.geom(i).name for i in c.geom))
   hits.update(pairs);depth.append(max([0]+[-1000*c.dist for c in d.contact]))
  a.append(dict(name=name,drives=m.nu,samples=len(depth),contact=sum(v>0 for v in depth),over08=sum(v>.8 for v in depth),pair=hits.most_common(1)[0][0],count=hits.most_common(1)[0][1]))
with open(out/'stress.csv','w') as fp:
 w=csv.DictWriter(fp,fieldnames=a[0]);w.writeheader();w.writerows(a)

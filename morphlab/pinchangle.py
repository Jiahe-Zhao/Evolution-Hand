from morphlab import p2ik,own,refine,pinch
from morphlab.pinch import *
raw=p2ik.setup;old=get
def rotate(m,d,deg):
 b=m.jnt_bodyid[m.nu-5] if m.nu==25 else m.jnt_bodyid[26]
 m.body_quat[b]=quat(R.from_euler('y',deg,degrees=True).as_matrix()@rot(m.body_quat[b]))
 mj.mj_setConst(m,d);mj.mj_resetData(m,d);mj.mj_forward(m,d)
def op(job):
 deg,i=job;folder=dest/f'angle{deg}';folder.mkdir(exist_ok=True)
 def setup(n,i):
  m,d,lift,gs,ids,vs=raw(n,i);deg and rotate(m,d,deg);d.qpos[:3]=lift;return m,d,lift,gs,ids,vs
 for mod in (p2ik,refine,own):mod.setup=setup;mod.out=folder
 c=('H00',i);p2ik.solve(c);refine.plan(c)
 return [deg,'opposition',i,sum(r[-1] for r in own.run(c) if r[2]!='old')]
def pin(job):
 deg,h=job;old.cache_clear();m,vs=old('H00');deg and rotate(m,mj.MjData(m),deg);pinch.get=lambda n:(m,vs)
 return [deg,h,-1,sum(pinch.run(('angle',h,k))[3] for k in [*range(12),*range(100,112)])]
if __name__=='__main__':
 angles=[-15,-10,-5,0,5,10,15]
 with Pool(20) as pool:
  rows=pool.map(op,[(a,i) for a in angles for i in range(4)])+pool.map(pin,[(a,h) for a in angles for h in modes])
 with open(dest/'angle.csv','w') as f:
  w=csv.writer(f);w.writerow(['angle','task','finger','passed']);w.writerows(rows)

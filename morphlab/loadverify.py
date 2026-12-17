from morphlab.load90 import *
data=read(out/'loads.csv')
with open(out/'check.csv','w') as f:
 w=csv.writer(f);w.writerow('name mode level expected observed delta_mm delta_deg'.split())
 for n in hands:
  rows=[r for r in data if r['hand']==n and r['shape']=='cylinder' and r['mm']=='50']
  code=next(r['code'] for r in rows if r['mode']=='control' and r['reason']=='ok')
  m,d,pos,peak=prepare((n,'cylinder',50,code));q=d.qpos.copy();vel=d.qvel.copy()
  for mode in reversed(modes):
   r=next(r for r in rows if r['mode']==mode and r['code']==code)
   row,_=branch(m,d,pos,peak,mode,float(r['level']))
   assert row[2]==r['reason'] and np.array_equal(q,d.qpos) and np.array_equal(vel,d.qvel)
   w.writerow([n,mode,row[1],r['reason'],row[2],row[6]-float(r['relative_mm']),row[7]-float(r['angle_deg'])])
m,d=model('H00','sphere',50);d.qpos[25:28]=[0,.4,0]
for mode,F,expected in [('load',[0,0,-.5,0,0,0],[0,0,-19.81,0,0,0]),('x',[.5,0,0,0,0,0],[10,0,-9.81,0,0,0]),('y',[0,.5,0,0,0,0],[0,10,-9.81,0,0,0]),('twist',[0,0,0,0,0,.005],[0,0,-9.81,0,0,400]),('off',[0,0,-.5,0,.0075,0],[0,0,-19.81,0,600,0])]:
 d.xfrc_applied[-1]=F;mj.mj_forward(m,d);assert np.allclose(d.qacc[-6:],expected)
print('verified')

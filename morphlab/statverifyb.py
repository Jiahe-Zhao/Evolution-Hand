from morphlab.static25b import *
rows=[]
for f in sorted(out.glob('L*.json')):
 for a in json.load(open(f)):
  t=a['data']
  if not t:continue
  n=a['name'];D=70 if n=='LH0020' else 50
  m,d=model(n,'sphere',D);d.qpos[:25]=t['q'];d.qpos[25:28]=t['center'];mj.mj_forward(m,d)
  assert all(c.dist>=0 for c in d.contact)
  assert np.all((m.jnt_range[:25,0]<=d.qpos[:25])&(d.qpos[:25]<=m.jnt_range[:25,1]))
  C={min(c.geom):c for c in d.contact if 19 in c.geom}
  torque=d.qfrc_bias[:25].copy();net=m.body_mass[-1]*m.opt.gravity;moment=np.zeros(3);gaps=[];mu=[];palm=0
  for i,F in zip(t['active'],t['force_N']):
   c=C[i];u=c.frame[:3]*(1 if c.geom[0]==i else -1);F=np.array(F);fn=F@u
   assert fn>.05
   mu.append(np.linalg.norm(F-u*fn)/fn);gaps.append(c.dist*1000)
   if i<16 and i%4==0:palm+=F[2]
   net+=F;moment+=np.cross(c.pos-d.qpos[25:28],F)
   J=np.zeros((3,m.nv));mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[i]);torque+=J[:,:25].T@F
  assert max(mu)<.8 and max(gaps)<.002 and np.linalg.norm(net)<1e-6 and np.linalg.norm(moment)<1e-5 and palm>.05 and all(abs(torque)<m.actuator_forcerange[:25,1])
  rows.append([n,a['dx'],a['dz'],a['trial'],t['digits'],t['angle'],max(gaps),max(mu),palm,max(abs(torque)),np.linalg.norm(net),np.linalg.norm(moment)])
with open(out/'audit.csv','w') as f:
 w=csv.writer(f);w.writerow('name dx dz trial fingers angle maxgap_mm mu_used palm_N torque_Nm force_error_N moment_error_Nm'.split());w.writerows(rows)
print(len(rows),len(set(tuple(r[:3]) for r in rows)))
for r in rows:
 if r[1:3]==[0,0] and r[4]==4:print(r[0],r[3],np.round(r[5:],9))

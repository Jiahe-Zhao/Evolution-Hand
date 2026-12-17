from morphlab.p33confirm import *
def audit(r):
 t=r['t'];name=r['name'];x=hand(name)
 P.xml=lambda t:x
 try:
  m,d=scene(t,nominal('sphere'),'equal')
 finally:P.xml=xml
 b,_=scene(t,nominal('sphere'),'equal')
 assert np.array_equal(m.exclude_signature,b.exclude_signature)
 for key in ['actuator_forcerange','actuator_gainprm','body_mass','geom_friction','geom_contype','geom_conaffinity','dof_damping']:
  assert np.allclose(getattr(m,key),getattr(b,key)),(key,name)
 assert abs(m.body_mass[:-1].sum()-.035947168405982666)<1e-8 and abs(m.actuator_forcerange[:,1].sum()-17.2)<1e-8
 mj.mj_forward(m,d);assert all(c.dist>=0 for c in d.contact)
 for pref in ['']+(['ulnar_'] if t==6 else []):
  n=pref+'link_1_2';assert np.allclose(m.body(n).pos,b.body(n).pos*r['thumb'])
 for i in range(2,2+min(4,t-1)):
  k=f'link_{i}_2';assert np.allclose(m.body(k).pos,b.body(k).pos*r['ratio']*r['fingers'])
  assert np.allclose(np.degrees(m.joint(f'digit_{i}_abduct').range),[-r['lateral_deg'],r['lateral_deg']])
 if t==6:
  for j in range(3):
   n='link_1_'+str(j)
   a,c=[np.fromstring(x.find(f".//mesh[@name='{p+n}']").get('vertex'),sep=' ').reshape(-1,3) for p in ['','ulnar_']]
   assert np.allclose(a*[-1,1,1],c)
 return dict(name=name,t=t,mass_g=m.body_mass[:-1].sum()*1000,torque=m.actuator_forcerange[:,1].sum(),excludes=m.nexclude)
if __name__=='__main__':
 group=sum((read(j) for j in ['I','G1','G2','R'] if (root/(j+'.csv')).exists()),[])
 with Pool(4) as pool:
  rows=pool.map(audit,group);print('passed',len(rows));dump('checks',rows)

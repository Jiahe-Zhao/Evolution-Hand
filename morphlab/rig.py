from morphlab.static25b import *
root=Path('results/palmtest')
def fmt(x):return ' '.join(map(str,x))
def rig(a):
 n=a['name'];D=70 if n=='LH0020' else 50;t=a['data'];ID=f"{n}_{a['dx']}_{a['dz']}_{a['trial']}"
 m,d=model(n,'sphere',D);d.qpos[:25]=t['q'];d.qpos[25:28]=t['center'];mj.mj_forward(m,d)
 i=max([i for i in t['active'] if i<16 and i%4==0],key=lambda i:t['normal_N'][t['active'].index(i)])
 c=next(c for c in d.contact if set(c.geom)=={i,19});u=c.frame[:3]*(1 if c.geom[0]==i else -1);f=t['force_N'][t['active'].index(i)];v=f-u*np.dot(u,f);v/=np.linalg.norm(v)
 b=m.geom_bodyid[i];x=ET.parse(f'results/wrap/{n}/T5.xml');g=x.findall('.//geom')[i];mesh=x.find(".//mesh[@name='%s']"%g.get('mesh'))
 xml=f"""<mujoco><option gravity="0 0 0" timestep=".001" iterations="20" integrator="implicitfast"/><asset>{ET.tostring(mesh,encoding='unicode')}</asset><worldbody><body pos="{fmt(d.xpos[b])}" quat="{fmt(d.xquat[b])}">{ET.tostring(g,encoding='unicode')}</body><body pos="{fmt(t['center'])}"><joint type="slide" axis="{fmt(u)}"/><joint type="slide" axis="{fmt(-v)}"/><geom type="sphere" size="{D/2000}" mass=".05" friction=".8 .005 .0001" solref=".004 1"/></body></worldbody></mujoco>"""
 M=mj.MjModel.from_xml_string(xml);r=mj.MjData(M);mj.mj_forward(M,r)
 assert abs(r.contact[0].dist-c.dist)<1e-7
 rows=[];F=np.zeros(6)
 for N in [.05,.10,.20]:
  mj.mj_resetData(M,r)
  for k in range(-250,1001):
   load=N*max(0,k)/1000;r.qfrc_applied[:]=[-N,load];mj.mj_step(M,r);fn=ft=0.
   for j,h in enumerate(r.contact):
    mj.mj_contactForce(M,r,j,F);fn+=F[0];ft+=(F[1:3]@h.frame.reshape(3,3)[1:])@v*(1 if h.geom[1]==1 else -1)
   if k==0:start=r.qpos[1]
   if k>=0 and k%5==0:rows.append([ID,i,N,k,load,fn,ft,1000*(r.qpos[1]-start),1000*r.qvel[1]])
   if k>=0 and abs(r.qpos[1]-start)>.003:break
 return rows
if __name__=='__main__':
 data=[a for f in sorted(out.glob('L*.json')) for a in json.load(open(f)) if a['data']]
 with Pool(18) as pool,open(root/'rig.csv','w') as f:
  w=csv.writer(f);w.writerow('id geom normal_N ms load_N actual_N friction_N slip_mm speed_mm_s'.split())
  for r in pool.imap(rig,data):w.writerows(r)

from morphlab.p40 import *
import csv,json
out=Path('results/p41');out.mkdir(parents=True,exist_ok=True)
pin=[[.2993,.3483,-.3863,.1066,.1061,-.091,.8241],[-.2093,.4804,1.1503,.289,1.1474,-.0346,.5077,.9099],[-.4036,.5453,.8094,.4255,1.4192,-.0845,.5299,.7103,.5484],[-.2776,.4687,.9622,.2994,1.438,-.0758,.3506,.5302,.4746,.4166]]
def targets(m,z):
 s=len(z['bend'][0]);u=np.zeros(m.nu);ns=len(z['spread'])
 for k in range(4):
  q=u.copy()
  if k==1:q[z['spread']]=np.linspace(-.14,.14,ns) if ns>1 else [-.14]
  elif k==2:q[z['thumb']+z['spread'][:1]+z['bend'][0]]=pin[s-1]
  else:
   q[z['thumb']]=[-.48,.05,-.12,.15,.15]
   for f in z['bend']:q[f]=1.15/s if k==0 else min(1.4,3.45/s)
  yield q
def run(f,s):
 name=f'H{f}{s}';xml=build(f,s,'results/p1topo/T5.xml' if Path('results/p1topo/T5.xml').exists() else 'T5.xml')
 (out/(name+'.xml')).write_text(xml)
 m=mj.MjModel.from_xml_string(xml);z=schema(m);d=mj.MjData(m);mj.mj_forward(m,d)
 mass=m.body_mass[m.body_dofnum>0].sum();tor=m.actuator_forcerange[:,1].sum()
 assert not d.ncon and m.nu==m.nq==m.nv==(f-1)*(s+1)+5
 assert np.all(m.body_inertia[m.body_mass>0]>0) and abs(mass-.0359471684)<1e-8 and abs(tor-17.2)<1e-7
 assert np.array_equal(m.actuator_trnid[:,0],np.arange(m.nu)) and np.all(m.actuator_gainprm[:,0]>0)
 for ix in z['bend']:assert abs(np.linalg.norm(d.site('end_'+m.body(m.jnt_bodyid[ix[-1]]).name).xpos-d.xanchor[ix[0]])-.076)<1e-7
 (out/(name+'.json')).write_text(json.dumps(z))
 trace=[];records=[];wrench=np.zeros(6)
 for k,q in enumerate(targets(m,z)):
  depths={};contact=[];err=[];vel=0;excess=0
  for i in range(3000):
   x=min(1,i/1050,(2700-i)/1050);x=max(0,x)
   d.ctrl[:]=q*(.5-.5*np.cos(x*np.pi));mj.mj_step(m,d)
   force=0
   for j,c in enumerate(d.contact):
    pair='/'.join(m.geom(h).name for h in c.geom)
    depths[pair]=max(depths.get(pair,0),-1000*c.dist)
    if set(c.geom)=={z['thumbtip'],z['tips'][0]}:
     mj.mj_contactForce(m,d,j,wrench);force+=wrench[0]
   if 1200<=i<1600:
    contact.append(force);err.append(max(abs(d.qpos-q)))
   if i%40==0:trace.append(np.r_[d.qpos,force])
   vel=max(vel,abs(d.qvel).max());excess=max(excess,(d.qpos-m.jnt_range[:,1]).max(),(m.jnt_range[:,0]-d.qpos).max())
  assert np.isfinite(d.qpos).all() and not any(w.number for w in d.warning)
  records.append(dict(name=name,phase=['bend','spread','oppose','fist'][k],nu=m.nu,mass_g=mass*1000,torque=tor,depth_mm=max(depths.values(),default=0),peak_rad_s=vel,excess_rad=excess,error_rad=max(err),return_rad=max(abs(d.qpos)),touch_ms=sum(v>.001 for v in contact),mean_N=np.mean(contact),pairs=json.dumps(depths)))
 np.save(out/(name+'.npy'),trace);return records
if __name__=='__main__':
 a=[row for f in range(2,7) for s in range(1,5) for row in run(f,s)]
 with open(out/'test.csv','w') as fp:
  w=csv.DictWriter(fp,fieldnames=a[0]);w.writeheader();w.writerows(a)

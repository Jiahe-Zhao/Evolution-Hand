from morphlab.equal import *
from morphlab.pinch import plan
from morphlab.wrap import ET,put
def disc(n):
 xml=ET.parse('results/wrap/'+n+'/T5.xml');xml.find('compiler').set('inertiafromgeom','auto')
 b=put(xml.find('worldbody'),'body',name='obj',pos=[0,.2,0]);put(b,'freejoint')
 put(b,'geom',name='obj',type='cylinder',size=[.015,.006],mass=.012,condim=4,friction=[.8,.005,.0001],solref=[.004,1])
 return mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))
def worker(args):
 n,h,k,j=args;m=disc(n);d=mj.MjData(m);ini,cmd,gs=plan(n,h,k);d.qpos[:]=ini;mj.mj_forward(m,d)
 v=np.zeros(6);mj.mj_geomDistance(m,d,18,19,.2,v)
 x=d.geom_xpos[18]-d.geom_xpos[3];x/=np.linalg.norm(x)
 y=np.cross([0,0,1],x);y/=np.linalg.norm(y);z=np.cross(x,y)
 R=Rotation.from_rotvec(x*j*np.pi/4)*Rotation.from_matrix(np.array([x,y,z]).T)
 ini[28:]=np.roll(R.as_quat(),1);pk=0
 for s in range(800):
  if s<300:d.qpos[25:]=ini[25:];d.qvel[25:]=0
  t=min(1,s/220);d.ctrl[:]=ini[:25]+(cmd-ini[:25])*t*t*(3-2*t);mj.mj_step(m,d)
  F,p=contact(m,d);pk=max(pk,p)
  if s>=700 and (min(F[18],F[3])<=.01 or pk>.8):return []
 ref=d.qpos[25:].copy();normal=Rotation.from_quat(np.roll(ref[3:],-1)).as_matrix()[:,2]
 rows=[]
 for i,w in enumerate([x,-x,np.cross(normal,x),-np.cross(normal,x)]):
  a,_=run(m,d,gs,w*3.35,np.zeros(3),630,200)
  code=h+str(j)+str(i);r=record(n,'disc',k,code,a,ref,830)
  axes=Rotation.from_quat(np.roll(a[:,28:32],-1,axis=1)).as_matrix()[:,:,2]
  tilt=np.degrees(np.arccos(np.clip(axes@normal,-1,1)));r['tilt']=min(tilt[-100:]);r['maxTilt']=max(tilt)
  r['passed']=int(r['passed'] and r['tilt']>=150 and r['maxshift']<=55)
  rows.append(r)
 return rows
if __name__=='__main__':
 with Pool(18) as pool,open(out/'disc.csv','w') as f:
  w=None
  for rows in pool.imap(worker,[(n,h,k,j) for n in hands for h in ['tip','pad'] for k in pick(n,h)[:2] for j in range(4)]):
   if not rows:continue
   if not w:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
   w.writerows(rows)

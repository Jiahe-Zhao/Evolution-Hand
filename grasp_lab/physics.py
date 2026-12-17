from morph import hand_xml
import numpy as np, mujoco as mj,copy,ctypes as C,xml.etree.ElementTree as ET
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as R
shapes=['sphere','cylinder','box','rock']
lib=C.CDLL('./rr.so')
branch=lib.run
branch.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_double,C.c_double,C.c_void_p]
def fmt(x):return ' '.join(map(str,x))
def schema(m):
 names=[m.joint(i).name for i in range(m.njnt)]
 idx=lambda name:m.joint(name).id
 roots=[int(n.split('_')[1]) for n in names if n.startswith('spread')]
 fingers=[[idx(n) for n in names if n.startswith(f'bend_{i}_')] for i in roots]
 return dict(spread=[idx(f'spread_{i}_0') for i in roots],bend=fingers,thumb=[i for i,n in enumerate(names) if not n.startswith(('bend','spread'))],tips=[m.geom(f'd{i}_{len(x)-1}').id for i,x in enumerate(fingers)],thumbtip=m.geom('link_1_2').id,palm=m.geom('palm_plate').id)
def sample(h,seed,i):
 rng=np.random.default_rng([seed,i,shapes.index(h)])
 x,z=rng.uniform(-15,15,2);height=rng.uniform(-5,5);tilt=rng.uniform(-30,30);yaw=rng.uniform(0,180)
 if h=='sphere':tilt=yaw=0
 rot=R.from_euler('yx',[yaw,tilt],degrees=True)
 com=rng.normal(size=3);com=com/np.linalg.norm(com)*5*rng.random()**(1/3)
 return dict(shape=h,seed=seed,i=i,x=x,z=z,height=height,tilt=tilt,yaw=yaw,quat=np.roll(rot.as_quat(),1).tolist(),com=com.tolist(),mu=rng.uniform(.4,1),mass=rng.uniform(20,150),D=rng.uniform(40,60),stone=int(rng.integers(1,10000000)))
def model(name,o,edit=None):
 x=hand_xml(name,o.get('digits',{}))
 if edit is not None:edit(x)
 b=ET.SubElement(x.find('worldbody'),'body',simple='false',name='object');ET.SubElement(b,'freejoint')
 h=o['shape'];r=o['D']/2000;kw=dict(type=h,size=str(r))
 if h=='box':kw['size']=fmt([r*.85,r,r*1.35])
 if h=='cylinder':kw['size']=fmt([r,r*1.9])
 if h=='rock':
  rng=np.random.default_rng(o['stone']);v=rng.normal(size=(62,3));v/=np.linalg.norm(v,axis=1)[:,None];v*=rng.uniform(.8,1.12,(62,1))*[1,.9,1.22]*r
  ET.SubElement(x.find('asset'),'mesh',name='stone',vertex=fmt(v.ravel()));kw=dict(type='mesh',mesh='stone')
 ET.SubElement(b,'geom',name='obj',mass=str(o['mass']/1000),friction=fmt([o['mu'],.005,.0001]),solref='.004 1',priority='2',**kw)
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));m.body_ipos[-1]+=np.array(o['com'])/1000;mj.mj_setConst(m,mj.MjData(m));return m
def bank(r,i,h,**overrides):
 o=sample(h,42000+r,i);o.update(**overrides);m=model('H64',o);d=mj.MjData(m);d.qpos[m.nu-5:m.nu]=[-.55,.05,0,0,0]
 d.qpos[-7:]=[(48+o['x']*.7)/1000,.14,(11+o['z']*.8)/1000,*o['quat']]
 for _ in range(15):
  mj.mj_fwdPosition(m,d);gap=min(mj.mj_geomDistance(m,d,j,m.ngeom-1,.25,None) for j in range(m.ngeom-1))
  if abs(gap-.001)<1e-6:break
  d.qpos[-6]-=gap-.001
 d.qpos[-6]+=.001+.00015*o['height'];o['pos']=d.qpos[-7:].tolist();return o
def paths(m,o,rng):
 z=schema(m);u=m.nu;z['thumb']=[j for j in z['thumb'] if j<u];d=mj.MjData(m);obj=m.ngeom-1;d.qpos[u:]=o['pos'];start=np.zeros(u);start[-5:]=[-.55,.05,0,0,0]
 start=np.asarray(o.get("pregrasp",start)).copy()
 groups=[ [i]+b for i,b in zip(z['spread'],z['bend'])]+[z['thumb']]
 gs=[[m.geom(f'd{i}_{j}').id for j in range(len(b))] for i,b in enumerate(z['bend'])]+[[obj-3,obj-2,obj-1]]
 ids=np.full(m.ngeom,-1)
 for i,g in enumerate(gs):ids[g]=i
 d.qpos[:u]=start;mj.mj_forward(m,d)
 assert not any(c.dist<0 for c in d.contact)
 mg=o['mass']*.00981;best=-1e6;feas=0
 for k in range(384):
  end=start.copy()
  end[-5:]=[.68,.47,.75,1.2,1.] if not k else rng.uniform([.35,.1,-.1,.45,.3],[.94,.71,1.48,1.49,1.49])
  for j,b in enumerate(z['bend']):
   end[b]=np.minimum(m.jnt_range[b,1],(3.95/len(b))*(rng.uniform(.55,1.55,len(b)) if k else 1))
   if k:end[z['spread'][j]]=rng.uniform(-.07,.07)
  if k<len(o.get('_ends',())) and o['_ends'][k] is not None:
   end=np.clip(o['_ends'][k],*m.jnt_range[:u].T)
  if '_cemEnds' in o:o['_cemEnds'].append(end.copy())
  # march until first object contact on each chain, then bisect
  q=start.copy();delta=end-start;active=set(range(len(gs)));blocked=set()
  for step in range(1,17):
   for j in active:q[groups[j]]=start[groups[j]]+delta[groups[j]]*step/16
   d.qpos[:u]=q;mj.mj_fwdPosition(m,d)
   hits=set()
   for c in d.contact:
    if c.dist>=0:continue
    hits.update(ids[g] for g in c.geom if ids[g] in active)
   for j in hits:
    idx=groups[j];a,b=(step-1)/16,step/16
    for _ in range(10):
     mid=(a+b)/2;d.qpos[idx]=start[idx]+mid*delta[idx];mj.mj_fwdPosition(m,d)
     if any(c.dist<0 and j in ids[c.geom] for c in d.contact):b=mid
     else:a=mid
    q[idx]=start[idx]+a*delta[idx];d.qpos[idx]=q[idx]
   active-=hits
   if not active:break
  d.qpos[:u]=q;mj.mj_forward(m,d)
  depth=max([0]+[-c.dist for c in d.contact]);A=[];J=[];directions=np.zeros((len(gs),u));touch=[]
  for j,g in enumerate(gs):
   w=np.zeros(6);dist,geom=min((mj.mj_geomDistance(m,d,l,obj,.2,None),l) for l in g)
   if dist>.00005:continue
   mj.mj_geomDistance(m,d,geom,obj,.2,w);n=w[3:]-w[:3]
   if np.linalg.norm(n)<1e-10:continue
   n/=np.linalg.norm(n);p=w[3:];t=np.cross(n,np.eye(3)[np.argmin(abs(n))]);t/=np.linalg.norm(t);v=np.cross(n,t)
   jac=np.zeros((3,m.nv));mj.mj_jac(m,d,jac,None,p,m.geom_bodyid[geom]);jac=jac[:,:u]
   directions[j]=jac.T@n/4;touch.append(j)
   for a in np.arange(8)*np.pi/4:
    b=n+o['mu']*(t*np.cos(a)+v*np.sin(a));A.append(np.r_[b,np.cross(p-d.xipos[-1],b)*40]);J.append(jac.T@b)
  ok=False;cost=100.
  if depth<1e-8 and len(touch)>=2:
   B=np.array(J).T;bias=d.qfrc_bias[:u];lim=m.actuator_forcerange[:,1]
   sol=linprog(np.ones(len(A)),A_ub=np.vstack([B,-B]),b_ub=np.r_[lim-bias,lim+bias],A_eq=np.array(A).T,b_eq=[0,0,mg,0,0,0],method='highs')
   if sol.success:ok=True;cost=sol.fun/mg;feas+=1
  score=100*ok+len(touch)+2*(len(gs)-1 in touch)-min(cost,30)*.25-depth*1e5
  item=(q,directions,k,len(touch),int(ok))
  if k==0:base=item
  if score>best:best=score;opt=item
  yield score,(start,ids,base,item,feas)
def _sync_distal(ctrl,pairs):
 # Orthogonal projection onto the 1:1 distal linkage. Same combined target.
 if pairs is not None:
  ctrl[pairs]=ctrl[pairs].mean(axis=1,keepdims=True)

def preview(m,o,plan,c):
 u=m.nu;d=mj.MjData(m);start,ids,base,opt,feas=plan
 q,dirs,k,num,ok=base if c==1 else opt
 mg=o['mass']*.00981;p=np.array(o['pos'][:3]);obj=m.ngeom-1
 d.qpos[:u]=start;d.qpos[u:]=o['pos'];d.ctrl[:]=start
 target=2*mg/o['mu']*o.get('grip',1);force=np.full(len(dirs),target);w=np.zeros(6);peak=slip=drift=contact=changes=0
 filt=np.zeros(len(dirs));deep=np.zeros(len(dirs));cap=target
 if c==4:force[:]=.85*cap
 for i in range(820):
  if i<700:d.qpos[u:]=o['pos'];d.qvel[u:]=0
  if i<=600 or c>=3 and i%5==0:
   a=min(i/600,1);d.ctrl[:]=np.clip(start+(q-start)*a+(force@dirs)*max(0,10*a-9),*m.jnt_range[:u].T)
   _sync_distal(d.ctrl,o.get('_sync_pairs'))
  mj.mj_step(m,d);sense=np.zeros(len(dirs));normal=0
  for j,ctc in enumerate(d.contact):
   if ctc.dist>=0:continue
   peak=max(peak,-1000*ctc.dist)
   if obj in ctc.geom:
    mj.mj_contactForce(m,d,j,w);normal+=w[0];l=ids[ctc.geom.sum()-obj]
    if l>=0:
     sense[l]+=w[0]
     if c==4:deep[l]=max(deep[l],-1000*ctc.dist)
  if c==4:
   filt+=.18*(sense-filt)
   if i>=590 and i%5==4:
    inc=np.clip(.04*(cap-filt),-.5,.16)
    risk=deep>.42
    inc[risk]=np.minimum(inc[risk],-.04-1.7*(deep[risk]-.42))
    force=np.clip(force+inc,.1,2.5*cap)
    deep[:]=0;changes+=int(np.any(abs((force-cap)@dirs)>1e-7))
  if c==3 and i>=600 and i%5==4:
   force=np.clip(force+.04*(target-sense),.1,2.5*target);changes+=int(np.any(abs((force-target)@dirs)>1e-6))
  if i>=700:slip=max(slip,1000*np.linalg.norm(d.qpos[u:u+3]-p))
  if i==769:midpoint=d.qpos[u:u+3].copy()
  if i>=770:drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-midpoint));contact+=int(normal>.01)
  if i==1099:last=d.qpos[u:u+3].copy()
  if i>=1100:contact+=normal>.01;drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-last))
  if peak>.8 or slip>10:break
 assert np.isfinite(d.qpos).all() and not any(v.number for v in d.warning)

 fail=int(peak>.8 or slip>10)
 spin=np.linalg.norm(d.qvel[-3:])
 risk=1000*fail+(820-i-1)*fail+slip+5*drift+.25*spin+2*max(0,peak-.42)+.1*(50-contact)
 return dict(risk=risk,earlyfail=fail,move=slip,tail=drift,omega=spin,peak=peak,loaded=contact)
def execute(m,o,plan,c,record=None):
 u=m.nu;d=mj.MjData(m);start,ids,base,opt,feas=plan
 q,dirs,k,num,ok=base if c==1 else opt
 mg=o['mass']*.00981;p=np.array(o['pos'][:3]);obj=m.ngeom-1
 d.qpos[:u]=start;d.qpos[u:]=o['pos'];d.ctrl[:]=start
 target=2*mg/o['mu']*o.get('grip',1);force=np.full(len(dirs),target);w=np.zeros(6);peak=slip=drift=contact=changes=0
 filt=np.zeros(len(dirs));deep=np.zeros(len(dirs));cap=target
 if c==4:force[:]=.85*cap
 for i in range(1200):
  if i<700:d.qpos[u:]=o['pos'];d.qvel[u:]=0
  if i<=600 or c>=3 and i%5==0:
   a=min(i/600,1);d.ctrl[:]=np.clip(start+(q-start)*a+(force@dirs)*max(0,10*a-9),*m.jnt_range[:u].T)
   _sync_distal(d.ctrl,o.get('_sync_pairs'))
  mj.mj_step(m,d);sense=np.zeros(len(dirs));normal=0
  for j,ctc in enumerate(d.contact):
   if ctc.dist>=0:continue
   peak=max(peak,-1000*ctc.dist)
   if obj in ctc.geom:
    mj.mj_contactForce(m,d,j,w);normal+=w[0];l=ids[ctc.geom.sum()-obj]
    if l>=0:
     sense[l]+=w[0]
     if c==4:deep[l]=max(deep[l],-1000*ctc.dist)
  if c==4:
   filt+=.18*(sense-filt)
   if i>=590 and i%5==4:
    inc=np.clip(.04*(cap-filt),-.5,.16)
    risk=deep>.42
    inc[risk]=np.minimum(inc[risk],-.04-1.7*(deep[risk]-.42))
    force=np.clip(force+inc,.1,2.5*cap)
    deep[:]=0;changes+=int(np.any(abs((force-cap)@dirs)>1e-7))
  if c==3 and i>=600 and i%5==4:
   force=np.clip(force+.04*(target-sense),.1,2.5*target);changes+=int(np.any(abs((force-target)@dirs)>1e-6))
  if i>=700:slip=max(slip,1000*np.linalg.norm(d.qpos[u:u+3]-p))
  if i==1099:last=d.qpos[u:u+3].copy()
  if i>=1100:contact+=normal>.01;drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-last))
  if record and i%getattr(record,'stride',10)==0:record(i,d,normal)
  if peak>.8 or slip>10:break
 assert np.isfinite(d.qpos).all() and not any(v.number for v in d.warning)
 stable=int(i==1199 and peak<=.8 and slip<=10 and drift<=1 and contact>=90)
 mask=''.join(str(branch(m._address,b._address,j,mg,o['D'],p.ctypes.data)) for j in range(9) for b in [copy.copy(d)]) if stable else '000000000'
 return dict(valid=1,feasible=int(feas>0),solutions=feas,chosen=k,touches=num,balanced=ok,stable=stable,mask=mask,all9=int(mask=='111111111'),depth=peak,slip=slip,drift=drift,contact=int(contact),updates=changes,stop=i)

import numpy as np,mujoco as mj,copy,json,csv,sys,ctypes as ct,time
from pathlib import Path
from multiprocessing import Pool
from scipy.optimize import linprog
from morphlab.p40 import schema,ET,fmt
from morphlab.p26 import sample,shapes
from morphlab.rr_loader import branch
out=Path('results/p42');out.mkdir(exist_ok=True)
def model(name,o):
 x=ET.parse('results/p41/'+name+'.xml').getroot();b=ET.SubElement(x.find('worldbody'),'body',simple='false',name='object');ET.SubElement(b,'freejoint')
 h=o['shape'];r=o['D']/2000;kw=dict(type=h,size=str(r))
 if h=='box':kw['size']=fmt([r*.85,r,r*1.35])
 if h=='cylinder':kw['size']=fmt([r,r*1.9])
 if h=='rock':
  rng=np.random.default_rng(o['stone']);v=rng.normal(size=(62,3));v/=np.linalg.norm(v,axis=1)[:,None];v*=rng.uniform(.8,1.12,(62,1))*[1,.9,1.22]*r
  ET.SubElement(x.find('asset'),'mesh',name='stone',vertex=fmt(v.ravel()));kw=dict(type='mesh',mesh='stone')
 ET.SubElement(b,'geom',name='obj',mass=str(o['mass']/1000),friction=fmt([o['mu'],.005,.0001]),solref='.004 1',priority='2',**kw)
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));m.body_ipos[-1]+=np.array(o['com'])/1000;mj.mj_setConst(m,mj.MjData(m));return m
def bank(r,i,h):
 o=sample(h,42000+r,i);m=model('H64',o);d=mj.MjData(m);d.qpos[m.nu-5:m.nu]=[-.55,.05,0,0,0]
 d.qpos[-7:]=[(48+o['x']*.7)/1000,.14,(11+o['z']*.8)/1000,*o['quat']]
 for _ in range(15):
  mj.mj_fwdPosition(m,d);gap=min(mj.mj_geomDistance(m,d,j,m.ngeom-1,.25,None) for j in range(m.ngeom-1))
  if abs(gap-.001)<1e-6:break
  d.qpos[-6]-=gap-.001
 d.qpos[-6]+=.001+.00015*o['height'];o['pos']=d.qpos[-7:].tolist();return o
def plan(m,o,rng):
 z=schema(m);u=m.nu;z['thumb']=[j for j in z['thumb'] if j<u];d=mj.MjData(m);obj=m.ngeom-1;d.qpos[u:]=o['pos'];start=np.zeros(u);start[-5:]=[-.55,.05,0,0,0]
 groups=[ [i]+b for i,b in zip(z['spread'],z['bend'])]+[z['thumb']]
 gs=[[m.geom(f'd{i}_{j}').id for j in range(len(b))] for i,b in enumerate(z['bend'])]+[[obj-3,obj-2,obj-1]]
 ids=np.full(m.ngeom,-1)
 for i,g in enumerate(gs):ids[g]=i
 d.qpos[:u]=start;mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return None
 mg=o['mass']*.00981;best=-1e6;feas=0
 for k in range(12):
  end=start.copy()
  end[-5:]=[.68,.47,.75,1.2,1.] if not k else rng.uniform([.35,.1,-.1,.45,.3],[.94,.71,1.48,1.49,1.49])
  for j,b in enumerate(z['bend']):
   end[b]=np.minimum(m.jnt_range[b,1],(3.95/len(b))*(rng.uniform(.55,1.55,len(b)) if k else 1))
   if k:end[z['spread'][j]]=rng.uniform(-.07,.07)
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
 return start,ids,base,opt,feas
def execute(m,o,plan,c):
 u=m.nu;d=mj.MjData(m);start,ids,base,opt,feas=plan
 q,dirs,k,num,ok=base if c==1 else opt
 mg=o['mass']*.00981;p=np.array(o['pos'][:3]);obj=m.ngeom-1
 d.qpos[:u]=start;d.qpos[u:]=o['pos'];d.ctrl[:]=start
 target=2*mg/o['mu'];force=np.full(len(dirs),target);w=np.zeros(6);peak=slip=drift=contact=changes=0
 for i in range(1200):
  if i<700:d.qpos[u:]=o['pos'];d.qvel[u:]=0
  if i<=600 or c==3 and i%5==0:
   a=min(i/600,1);d.ctrl[:]=np.clip(start+(q-start)*a+(force@dirs)*max(0,10*a-9),*m.jnt_range[:u].T)
  mj.mj_step(m,d);sense=np.zeros(len(dirs));normal=0
  for j,ctc in enumerate(d.contact):
   if ctc.dist>=0:continue
   peak=max(peak,-1000*ctc.dist)
   if obj in ctc.geom:
    mj.mj_contactForce(m,d,j,w);normal+=w[0];l=ids[ctc.geom.sum()-obj]
    if l>=0:sense[l]+=w[0]
  if c==3 and i>=600 and i%5==4:
   force=np.clip(force+.04*(target-sense),.1,2.5*target);changes+=int(np.any(abs((force-target)@dirs)>1e-6))
  if i>=700:slip=max(slip,1000*np.linalg.norm(d.qpos[u:u+3]-p))
  if i==1099:last=d.qpos[u:u+3].copy()
  if i>=1100:contact+=normal>.01;drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-last))
  if peak>.8 or slip>10:break
 assert np.isfinite(d.qpos).all() and not any(v.number for v in d.warning)
 stable=int(i==1199 and peak<=.8 and slip<=10 and drift<=1 and contact>=90)
 mask=''.join(str(branch(m._address,b._address,j,mg,o['D'],p.ctypes.data)) for j in range(9) for b in [copy.copy(d)]) if stable else '000000000'
 return dict(valid=1,feasible=int(feas>0),solutions=feas,chosen=k,touches=num,balanced=ok,stable=stable,mask=mask,all9=int(mask=='111111111'),depth=peak,slip=slip,drift=drift,contact=int(contact),updates=changes,stop=i)
def task(arg):
 name,r,o=arg;m=model(name,o);a=plan(m,o,np.random.default_rng([423,r,o['i'],shapes.index(o['shape'])]))
 return [dict(name=name,rep=r,h=o['shape'],i=o['i'],mode=c,**(execute(m,o,a,c) if a else dict(valid=0,feasible=0,solutions=0,chosen=-1,touches=0,balanced=0,stable=0,mask='000000000',all9=0,depth='',slip='',drift='',contact=0,updates=0,stop=-1))) for c in (1,2,3)]
if __name__=='__main__':
 N=int(sys.argv[1]);start=time.time()
 with Pool(24) as pool:
  for r in range(1,4 if N==50 else 2):
   O=pool.starmap(bank,[(r if N==50 else 9,i,h) for i in range(N) for h in shapes])
   tag=f'b{N}_{r}';(out/(tag+'.json')).write_text(json.dumps(O))
   with open(out/(tag+'.csv'),'w') as f:
    for j,a in enumerate(pool.imap(task,[(f'H{l}{s}',r,o) for o in O for l in range(2,7) for s in range(1,5)])):
     if not j:w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader()
     w.writerows(a)
     if j%100==99:f.flush();print(r,j+1,time.time()-start,flush=True)

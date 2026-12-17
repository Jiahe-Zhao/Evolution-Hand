from morphlab.disc import *
import sys
out=folder/'rolling';out.mkdir(exist_ok=True)
def setup(n,k,j):
 m=disc(n);d=mj.MjData(m);ini,cmd,gs=plan(n,'tripod',k);d.qpos[:]=ini;mj.mj_forward(m,d)
 V=[]
 for g in gs:
  v=np.zeros(6);mj.mj_geomDistance(m,d,g,19,.2,v);V.append(v[:3]-ini[25:28])
 x=V[0]/np.linalg.norm(V[0]);z=np.cross(x,V[1]-V[2]);z/=np.linalg.norm(z);y=np.cross(z,x)
 R=Rotation.from_rotvec(x*j*.28)*Rotation.from_matrix(np.array([x,y,z]).T)
 ini[28:]=np.roll(R.as_quat(),1);d.qpos[:]=ini;mj.mj_forward(m,d)
 ds=[]
 for sl,J,u,gap in vecs(m,d,gs):
  v=J.T@u;ds.append(v/(v@v))
 cmd[20:25]+=.00075*ds[0];pre=cmd.copy();pre[5:10]-=.0025*ds[2]
 for s in range(750):
  if s<300:d.qpos[25:]=ini[25:];d.qvel[25:]=0
  t=min(1,s/220);d.ctrl[:]=ini[:25]+(cmd+(pre-cmd)*np.clip((s-340)/150,0,1)-ini[:25])*t*t*(3-2*t);mj.mj_step(m,d)
  F,p=contact(m,d)
  if p>.8 or s>=650 and (min(F[18],F[3])<=.01 or F[5:8].sum()>.01):return
 return m,d,cmd,ds,x,y
@lru_cache(None)
def init(arg):
 n,k,j=arg;b=setup(n,k,j)
 if not b:return []
 m,base,cmd,ds,x,y=b;ref=base.qpos[25:].copy();normal=Rotation.from_quat(np.roll(ref[3:],-1)).as_matrix()[:,2];rows=[]
 for mode in [1]:
  d=copy.copy(base);tr=[];seq=0;release=None
  for s in range(480):
   if mode:
    if s%5==0:
     F,_=contact(m,d)
     sl,J,u,gap=vecs(m,d,[7])[0]
     v=J.T@u
     step=np.clip(.18*max(0,gap)+.00012*(.22-F[7]),-.00006,.00016)
     d.ctrl[sl]=np.clip(d.ctrl[sl]+step*v/(v@v+1e-8),*m.jnt_range[sl].T)
    if release!=None:d.ctrl[:5]=np.clip(cmd[:5]-.003*ds[1]*min(1,(s-release)/130),*m.jnt_range[:5].T)
   mj.mj_step(m,d);F,p=contact(m,d);tr.append([*d.qpos,*F,p,*d.ctrl])
   seq=seq+1 if min(F[3],F[7],F[18])>.01 else 0
   if seq>=30 and release==None:release=s
   if p>.8 or np.linalg.norm(d.qpos[25:28]-ref[:3])>.07:break
  if len(tr)<480:
   continue
  return m,d,tr,x,y,ref,normal
cases=[('S005',9,-2),('S105',11,-1),('S109',9,-2)]
def evaluate(case,code,a,ref,normal):
 n,k,j=case
 r=record(n,'disc',k,code,a,ref,len(a),save=False)
 axes=Rotation.from_quat(np.roll(a[:,28:32],-1,axis=1)).as_matrix()[:,:,2]
 tilt=np.degrees(np.arccos(np.clip(axes@normal,-1,1)))
 F=a[:,32:51];zones=np.stack([F[:,4*l+1:4*l+4].sum(1) for l in range(4)]+[F[:,16:].sum(1),F[:,[0,4,8,12]].sum(1)],1)
 bad=np.flatnonzero(((zones>.01).sum(1)<2)|(a[:,52]>.8));stop=bad[0] if len(bad) else len(a)
 stage=0;count=0
 for t in range(480,len(a)):
  goal=stage%2;cond=F[t,18]>.01 and F[t,3+4*goal]>.01
  if stage%2==0:cond=cond and F[t,7]>.01
  else:cond=F[t,18]>.01 and F[t,3]>.01 and zones[t,1]<=.01
  count=count+1 if cond else 0
  if count>=(30 if stage==0 else 100):
   stage+=1;count=0
   if stage==2:break
 r.update(tilt=min(tilt[-100:]),maxTilt=max(tilt),supported=max(tilt[:stop],default=0),support_ms=stop,overlap=int(stage>=1),return_swap=int(stage==2))
 r['stable']=int(r['passed'] and r['maxshift']<=55 and len(a)>=1310)
 r['passed']=int(r['stable'] and r['tilt']>=150)
 return r
def old(case):
 m,d,tr,x,y,ref,N=init(case)
 for i,v in enumerate([x,-x,y,-y]):
  a,_=run(m,d,[18,7],v*3.35,np.zeros(3),630,200)
  a=np.vstack([tr,a]);r=evaluate(case,'base'+str(i),a,ref,N);t=r['support_ms']
  print(case[0],i,t,a[min(t,len(a)-1),[35,39,50]].round(3),r['stable'],round(r['tilt'],2),round(r['supported'],2))
  np.save(out/(case[0]+'_base'+str(i)),a)
if __name__=='__main__' and len(sys.argv)==1:
 for c in cases:old(c)
def trial(arg,save=False):
 ci,seed=arg;case=cases[ci];m,base,tr,x,y,ref,N=init(case);d=copy.copy(base);tr=list(tr)
 rng=np.random.default_rng(seed);phi=rng.uniform(-np.pi,np.pi);axis=x*np.cos(phi)+y*np.sin(phi);axis/=np.linalg.norm(axis)
 load=rng.uniform(.14,.55);gain=rng.uniform(.00014,.0006);speed=rng.uniform(.011,.04);bias=rng.uniform(0,.09)
 rate=rng.uniform(.3,1.6);rad=rng.uniform(.25,1.25)
 shiftGoal=np.zeros(3)
 if seed>=200:
  bias=rng.uniform(.005,.05);shiftGoal=np.array([rng.uniform(-.04,.01),rng.uniform(-.02,.02),rng.uniform(-.02,.02)])
  rate=rng.uniform(.35,.98);speed=rng.uniform(.02,.052)
 if 520<=seed<820:
  rate=rng.uniform(.4,1.3)
 stage=0;count=0;released=None;dt=8;dist=np.empty(6);J=np.zeros((3,m.nv));eye=np.eye(3)*.000015
 if 520<=seed<820:
  d,tr=returnpose(ci);d=copy.copy(d);tr=list(tr);stage=2
 for s in range(1400 if 520<=seed<820 else 1860):
  if 520<=seed<820:s+=460
  if save==3 and s==460:return d,tr
  if s%dt==0 and s<1660:
   F,_=contact(m,d);p=d.qpos[25:28]
   spin=axis*speed*max(0,min(1,(s-460)/140,(1660-s)/180))
   for g,sl in [(3,slice(0,5)),(7,slice(5,10)),(18,slice(20,25))]:
    gap=mj.mj_geomDistance(m,d,g,19,.1,dist);r=dist[:3]-p
    u=-r/(np.linalg.norm(r)+1e-10)
    if abs(gap)>1e-8 and gap<.04:
     normal=(dist[3:]-dist[:3])/gap
     if normal@u>.1:u=normal
    mj.mj_jac(m,d,J,None,dist[:3],m.geom_bodyid[g]);K=J[:,sl]
    target=load if g==18 else load*.60
    if g==7 and (stage==1 or stage==2 and s<460):target=-.2
    if g==7 and stage==2 and s>=460:target=load*.55
    shift=np.clip((target-F[g])*gain+max(gap,0)*(.18 if target>0 else -.15),-.0002,.00035)
    dp=shift*u
    if target<0 and gap>.0015:continue
    if s<460 and g==7 and stage==0:
     if seed<820:continue
     dp=u*np.clip(.00008*(.15-F[7]),-.00005,.00005)
    if s<460 and g==18:continue
    if s<460 and g==3:shift=np.clip(.18*max(gap,0)+.0002*((.13 if seed>=820 else .26)-F[g]),-.00008,.00021);dp=shift*u
    if target>0 and gap<.001 and s>=460:
     dp+=np.cross(spin,r)*rad+np.clip((ref[:3]+shiftGoal*min(1,(s-460)/700)-p)*bias,-.00038,.00038)
    dq=K.T@np.linalg.solve(K@K.T+eye,dp)
    d.ctrl[sl]=np.clip(d.ctrl[sl]+np.clip(dq*rate,-.04,.04),*m.jnt_range[sl].T)
  mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
  if stage<2:
   ok=min(F[3],F[18])>.01 and (F[7]>.01 if stage==0 else F[5:8].sum()<=.01)
   count=count+1 if ok else 0
   if count>=(30 if stage==0 else 100):stage+=1;count=0
  if peak>.8 or np.linalg.norm(d.qpos[25:28]-ref[:3])>.055:break
 if save==2:return d,np.array(tr)
 a=np.array(tr);r=evaluate(case,str(seed),a,ref,N)
 r['stable']*=int(len(a)==2340);r['passed']*=r['stable']
 if save:np.save(out/(case[0]+'_'+str(seed)),a)
 return r
@lru_cache(None)
def returnpose(ci):return trial((ci,[457,336,490][ci]),3)
def batch(start,num,file):
 with Pool(22) as pool,open(out/(file+'.csv'),'w') as f:
  w=None
  for r in pool.imap_unordered(trial,[(c,k) for k in range(start,start+num) for c in range(3)]):
   if not w:w=csv.DictWriter(f,fieldnames=r.keys());w.writeheader()
   w.writerow(r);f.flush()
if __name__=='__main__' and len(sys.argv)>1:batch(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])

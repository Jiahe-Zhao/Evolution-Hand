from morphlab.phase72 import *
out=folder/'phaseB';out.mkdir(exist_ok=True)
def early(arg):
 n,j=arg;case=(n,5,-2);seed=214 if n=='S072' else 336
 start=([520,592,656,744] if seed==214 else [1096,1128,1160,1184])[j//8]
 scale=[0,.005,.015,.04,.1,.22,.45,.8][j%8] if j//8==0 else [-.045,.001,.008,.025,.07,.14,.3,.6][j%8]
 m,base,tr,x,y,ref,N=init(case);d=copy.copy(base);tr=list(tr)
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
    if start<=s<start+208 and target>0:target*=1+scale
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

 a=np.array(tr);r=measure(case,str(j),a);r['stable']*=int(len(a)==2340)
 r.update(start=start+480,scale=scale,end_N=a[-1,32:51].sum())
 return (d,a,r) if __name__!="__main__" else (None,None,r)
if __name__=='__main__':
 with Pool(20) as pool:
  rows=pool.map(early,[(n,j) for n in subjects for j in range(32)])
 write('early.csv',[r for d,a,r in rows])
 for d,a,r in rows:
  if r['stable'] and r['return_swap']:
   print(r['name'],r['code'],*[round(r[k],2) for k in ['tilt','loss_ms','peak_N','end_N','maxshift']])

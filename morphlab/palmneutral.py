from morphlab.pfit import *
settings={'sphere':[(x,z,0) for x in (36,44,51,57) for z in (0,10,20)],'cylinder':[(x,z,a) for x,z in [(42,26),(48,22),(54,18),(47,36)] for a in (-20,-32,-44)]}
bank={('sphere',30):'f29 f5 f16 f17 f28 r7 r20 r22 r34 r35',('sphere',50):'f16 f28 f14 f19 f22 f26 f31 f34 f4 f7',('sphere',70):'f1 f13 f23 f9 f11 f25 f30 f6 f16 f21',('cylinder',30):'r11 r23 r35 r2 r8 r14 r17 r20 r26 r29',('cylinder',50):'r26 r2 r7 r11 r14 r17 r19 r29 r35 r10',('cylinder',70):'r2 r14 r17 r26 r8 r16 r20 r22 r32 r34'}
focus=[(x,z,0) for x in (49,53,57,61) for z in (9,16,23)]
def test(arg):
 n,h,D,code=arg;k=int(code[1:]);tight=code[0]=='f';m,d=model(n,h,D)
 for spread in np.arange(0,.16,.005):
  d.qpos[[6,11]]=np.clip([spread,-spread],*m.jnt_range[[6,11]].T)
  mj.mj_fwdPosition(m,d)
  if not any(c.dist<0 and max(c.geom)<16 for c in d.contact):break
 x,z,angle=(focus if tight else settings[h])[k%12];pos=place(m,d,D,x,z,angle)
 err=[n,h,D,code,0,'init',0,0,0,0,0,0,0,0,0,0,0]
 if any(c.dist<0 and min(c.geom)<16 and 19 in c.geom for c in d.contact):return err
 axis=d.geom_xmat[19].reshape(3,3)[:,2].copy();choices=[]
 for q,P,g in poses(m,d):
  if g<.15:continue
  score=abs(g-2)+.19*abs(P[-1,1]-pos[1]*1000-D*.36)+.14*abs(P[-1,2]-z)+.1*abs(P[-1,0]-x)
  choices.append((score,q.copy()))
 if not choices:return err
 q=min(choices,key=lambda a:a[0])[1];d.qpos[20:25]=q;mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return err
 cmd=d.qpos[:25].copy();goal=cmd.copy();jac=np.zeros((3,m.nv));dist=np.zeros(6)
 g=min(range(16,19),key=lambda i:mj.mj_geomDistance(m,d,i,19,.2,None))
 mj.mj_geomDistance(m,d,g,19,.2,dist);mj.mj_jac(m,d,jac,None,dist[:3],m.geom_bodyid[g])
 v=jac[:,20:25].T@(dist[3:]-dist[:3]);goal[20:]+=v/max(np.linalg.norm(v),1e-10)*.35
 for i in range(4):goal[i*5:i*5+5]=([.045,(i-1.5)*.105-.04,1.45,1.25,.8125] if tight else [.045,(1.5-i)*.05,1.38,1.48,.962])
 goal=np.clip(goal,*m.jnt_range[:25].T);inc=(goal-cmd)/600
 scale=[.008,.016,.026,.017][k//12%4];stopped=np.zeros(25,bool)
 peak=slip=0;trace=[];f=np.zeros(6);prox=0;minangle=180;angles=[];support=[]
 for s in range(1200):
  if s<700:d.qpos[25:]=pos;d.qvel[25:]=0
  if s<600:cmd+=inc
  d.ctrl[:]=cmd;mj.mj_step(m,d)
  F=np.zeros(6);a=[];b=[];mid=False;up=0
  for j,c in enumerate(d.contact):
   if c.dist>=0:continue
   peak=max(peak,-1000*c.dist)
   if 19 not in c.geom:
    if s<600 and c.dist<-.00008:
     for gg in c.geom:
      st=5*(gg//4);sl=slice(st,st+5)
      if np.any(inc[sl]):cmd[sl]=d.qpos[sl];inc[sl]=0
    continue
   g=min(c.geom);mj.mj_contactForce(m,d,j,f);idx=g//4
   if g<16 and g%4==0:idx=5
   F[idx]+=f[0]
   if s>=1100:
    sign=1 if c.geom[0]==19 else -1
    if idx==5:up-=sign*(f[:3]@c.frame.reshape(3,3))[2]
    elif f[0]>.001:
     (a if idx==4 else b).append(sign*c.frame[:3]);mid|=idx<4 and g%4!=3
   if s<600:
    start=20 if g>=16 else 5*(g//4);end=25 if g>=16 else start+[1,3,5,5][g%4]
    if not stopped[end-1]:
     sl=slice(start,end);vec=inc[sl].copy();cmd[sl]=d.qpos[sl]+scale*vec/max(np.linalg.norm(vec),1e-8);inc[sl]=0;stopped[sl]=True
  if s<680:
   for bi in range(5):
    sl=slice(bi*5,bi*5+5)
    if F[bi]>2.5 or np.max(abs(cmd[sl]-d.qpos[sl]))>.055:
     cmd[sl]=d.qpos[sl]+.8*(cmd[sl]-d.qpos[sl])
    if F[bi]>2.5:inc[sl]=0
  if s>=1100:
   prox+=mid;support.append(up)
   angles.append(max([0]+[np.degrees(np.arccos(np.clip(v@w,-1,1))) for v in a for w in b]))
  trace.append([*d.qpos,*F,peak,up])
  if s>=700:slip=max(slip,1000*np.linalg.norm(d.qpos[25:28]-pos[:3]))
  if slip>15:break
 A=np.array(trace);F=A[-100:,32:38];palm=F[:,5].min();th=F[:,4].min();count=(F[:,:4]>.01).sum(1).min()
 ang=min(angles,default=0)
 reason='drop' if slip>10 else 'depth' if peak>.8 else 'thumb' if th<=.01 else 'digits' if count<2 else 'wrap' if ang<100 or prox<90 else 'palm' if palm<.05 else 'ok'
 if reason=='ok' and (np.mean(support)<.05 or min(support)<=0):reason='support'
 if n in hands:np.save(root/f'final{n}{h}{D}_{code}.npy',A.astype('f'))
 return [n,h,D,code,int(reason=='ok'),reason,peak,slip,count,th,ang,prox,palm,F[:,5].mean(),np.mean(support) if support else 0,min(support,default=0),sum(A[700:,37]>.05)]
header='name shape mm trial passed reason peak slip fingers thumb angle proximal palmMin palmMean palmUp upMin palmMs'.split()
def run(pool,names,file):
 with open(root/file,'w') as f:
  w=csv.writer(f);w.writerow(header)
  for r in pool.imap(test,[(n,h,D,k) for n in names for (h,D),codes in bank.items() for k in codes.split()],chunksize=3):
   assert len(r)==len(header)
   w.writerow(r);f.flush()
if __name__=='__main__':
 ns=[];baseline=list(csv.DictReader(open(root/'batch.csv')))
 for n in sorted(set(r['name'] for r in baseline)):
  m,d=model(n,'sphere',30);mj.mj_forward(m,d)
  if any(c.dist<0 and max(c.geom)<16 for c in d.contact):
   ns.append(n)
   for sp in np.arange(0,.16,.005):
    d.qpos[[6,11]]=np.clip([sp,-sp],*m.jnt_range[[6,11]].T);mj.mj_fwdPosition(m,d)
    if not any(c.dist<0 and max(c.geom)<16 for c in d.contact):break
   print(n,sp,flush=True)
 with Pool(20) as pool:run(pool,ns,'retry.csv')
 with open(root/'adjusted.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=header);w.writeheader()
  w.writerows(r for r in baseline if r['name'] not in ns);w.writerows(csv.DictReader(open(root/'retry.csv')))

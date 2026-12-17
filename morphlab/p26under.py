from morphlab.p26 import *
from collections import Counter
def sim(m,d,t,o,ctrl,rec=None,opt=(0,1,1,1,1,1),data=None):
 n,gp,seg,tips=roles(m,t);u=m.nu;obj=m.ngeom-1
 chains=[int(m.geom(g).name.split('_')[1])-2 if a==t else a for g,a in enumerate(gp)]
 thenar=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'ulnar_thenar')
 row=dict(reason='init',ok=0,valid=0,free_ms=0,slip=None,depth=None,peak_N=None,work_mJ=None,thumb=None,count=None,angle=None,prox_ms=None,palm=None,up=None,upMin=None,extra_ms=None)
 if ctrl is None:return row
 mj.mj_resetData(m,d);cmd=ctrl[0].copy();inc=(ctrl[1]-cmd)/600
 d.qpos[:u]=cmd;pos=o['pos'];d.qpos[u:]=pos;mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return row
 row['valid']=1;peak=slip=force=work=0;f=np.zeros(6);prox=extra=0;W=[];stopped=np.zeros(u,bool)
 lead,speed,press,top,ordinary,topdelay=opt
 for s in range(1200):
  if s<700:d.qpos[u:]=pos;d.qvel[u:]=0
  if s<600:
   if s>=lead:cmd[:20]+=inc[:20]*(600/(600-lead))
   if s<600/speed:cmd[20:25]+=inc[20:25]*speed
   if s>=topdelay:cmd[25:]+=inc[25:]*(600/(600-topdelay))
  d.ctrl[:]=cmd;mj.mj_step(m,d);work+=abs(d.actuator_force*d.actuator_velocity).sum()
  Z=np.zeros(t+1);zz=0;F=np.zeros(t+1);a=[];b=[];mid=False;up=0
  for j,c in enumerate(d.contact):
   if c.dist>=0:continue
   peak=max(peak,-1000*c.dist)
   g1,g2=c.geom
   if g1!=obj and g2!=obj:
    if s<600 and c.dist<-.00008:
     for gg in (g1,g2):
      st=5*chains[gg];sl=slice(st,st+5)
      if inc[sl].any():cmd[sl]=d.qpos[sl];inc[sl]=0
    continue
   g=min(g1,g2);idx=gp[g];mj.mj_contactForce(m,d,j,f);force=max(force,f[0])
   if g!=thenar:F[idx]+=f[0]
   Z[idx]+=(1 if g2==obj else -1)*(f[:3]@c.frame.reshape(3,3))[2]
   if idx==4:zz+=f[0]*(c.pos[2]-d.xpos[-1,2])*1000
   if s>=1100 and g!=thenar:
    sign=1 if g1==obj else -1
    if idx==t:up-=sign*(f[:3]@c.frame.reshape(3,3))[2]
    elif f[0]>.001:
     (a if idx>=n else b).append(sign*c.frame[:3]);mid|=idx<n and not m.geom(g).name.endswith('_3')
   if s<600:
    st=5*chains[g];end=st+seg[g]
    if not stopped[end-1]:
     sl=slice(st,end);vec=inc[sl].copy();cmd[sl]=d.qpos[sl]+.016*(press if st==20 else top if st==25 else ordinary)*vec/max(np.linalg.norm(vec),1e-8);inc[sl]=0;stopped[sl]=True
  if s<680:
   err=(cmd-d.qpos[:u]).reshape(t,5);mask=(F[:t]>2.5)|(abs(err).max(axis=1)>.055)
   cmd.reshape(t,5)[mask]-=.2*err[mask];inc.reshape(t,5)[F[:t]>2.5]=0
  if data is not None:data.append([s+1,zz/max(F[4],1e-9),*Z,*F,np.linalg.norm(d.qpos[u:u+3]-pos[:3])*1000,peak])
  if rec is not None:rec.append(d.qpos.copy())
  if s>=1100:
   prox+=mid;extra+=t==6 and F[5]>.01
   angle=np.degrees(np.arccos(np.clip(min((v@w for v in a for w in b),default=1),-1,1)))
   W.append([max(F[n:t]),sum(F[:n]>.01),angle,F[t],up])
  if s>=700:slip=max(slip,1000*np.linalg.norm(d.qpos[u:u+3]-pos[:3]))
  if slip>15:break
 th,count,ang,palm,umin=np.min(W,axis=0) if len(W)==100 else [0]*5
 avg=np.mean(np.asarray(W)[:,4]) if len(W)==100 else 0
 why='drop' if slip>10 else 'depth' if peak>.8 else 'thumb' if th<=.01 else 'digits' if count<2 else 'wrap' if ang<100 or prox<90 else 'palm' if palm<.05 else 'support' if avg<.05 or umin<=0 else 'ok'
 row.update(reason=why,ok=int(why=='ok'),slip=slip,free_ms=s-699,depth=peak,peak_N=force,work_mJ=work)
 if len(W)==100:row.update(thumb=th,count=count,angle=ang,prox_ms=prox,palm=palm,up=avg,upMin=umin,extra_ms=extra)
 return row
o=next(r for r in json.load(open(out/'2603.json')) if r['shape']=='sphere' and r['i']==89)
m,d=scene(6,o,'equal');orig=plan(m,d,6,o)
base=plan(*scene(5,o,'equal'),5,o)
def control(q,hi,scale=1,top=1):
 mj.mj_resetData(m,d);d.qpos[-7:]=o['pos'];d.qpos[20:30]=np.r_[q,hi];mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return
 start=d.qpos[:30].copy();goal=np.r_[base[1],hi];J=np.zeros((3,m.nv));dist=np.zeros(6)
 for i,gs in enumerate(roles(m,6)[3]):
  g=min(gs,key=lambda g:mj.mj_geomDistance(m,d,g,m.ngeom-1,.25,None));gap=mj.mj_geomDistance(m,d,g,m.ngeom-1,.25,dist)
  mj.mj_jac(m,d,J,None,dist[:3],m.geom_bodyid[g]);sl=slice(20+i*5,25+i*5)
  v=J[:,sl].T@(dist[3:]-dist[:3]);goal[sl]=start[sl]+v/max(np.linalg.norm(v),1e-10)*.35*(scale if not i else top)
 return start,np.clip(goal,*m.jnt_range[:30].T)
def test(args,verbose=False):
 q,hi,scale,top,opt=args;c=control(q,hi,scale,top)
 if c is None:return
 H=[];r=sim(m,d,6,o,c,opt=opt,data=H);a=np.array(H)
 if verbose:
  print(r);print(np.round(a[[599,699,710,-1]][:,[0,1,6,7,8,13,14,16]],3))
 if r['free_ms']!=500:return
 w=a[700:]
 return [r['ok'],r['slip'],r['depth'],r['palm'],r['up'],r['angle'],r['count'],r['prox_ms'],w[:,6].mean(),w[:,6].min(),w[:,1].max(),w[:,7].mean(),w[:,14].mean(),a[699,6],r['peak_N'],r['reason']]
if __name__=='__main__':
 print('baseline');test([orig[0][20:25],orig[0][25:],1,1,[0,1,1,1,1,0]],True)
 for hi in [np.zeros(5),orig[0][25:]]:
  test([base[0][20:],hi,1,0,[100,2,1,1,1,300]],True)

from morphlab.p26 import *
from collections import Counter
def sim(m,d,t,o,ctrl,rec=None):
 n,gp,seg,tips=roles(m,t);u=m.nu;obj=m.ngeom-1
 chains=[int(m.geom(g).name.split('_')[1])-2 if a==t else a for g,a in enumerate(gp)]
 thenar=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'ulnar_thenar')
 row=dict(reason='init',ok=0,valid=0,free_ms=0,slip=None,depth=None,peak_N=None,work_mJ=None,thumb=None,count=None,angle=None,prox_ms=None,palm=None,up=None,upMin=None,extra_ms=None)
 if ctrl is None:return row
 mj.mj_resetData(m,d);cmd=ctrl[0].copy();inc=(ctrl[1]-cmd)/600
 d.qpos[:u]=cmd;pos=o['pos'];d.qpos[u:]=pos;mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return row
 row['valid']=1;peak=slip=force=work=0;f=np.zeros(6);prox=extra=0;W=[];stopped=np.zeros(u,bool)
 for s in range(1200):
  if s<700:d.qpos[u:]=pos;d.qvel[u:]=0
  if s<600:cmd+=inc
  d.ctrl[:]=cmd;mj.mj_step(m,d);work+=abs(d.actuator_force*d.actuator_velocity).sum()
  F=np.zeros(t+1);a=[];b=[];mid=False;up=0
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
   if s>=1100 and g!=thenar:
    sign=1 if g1==obj else -1
    if idx==t:up-=sign*(f[:3]@c.frame.reshape(3,3))[2]
    elif f[0]>.001:
     (a if idx>=n else b).append(sign*c.frame[:3]);mid|=idx<n and not m.geom(g).name.endswith('_3')
   if s<600:
    st=5*chains[g];end=st+seg[g]
    if not stopped[end-1]:
     sl=slice(st,end);vec=inc[sl].copy();cmd[sl]=d.qpos[sl]+.016*vec/max(np.linalg.norm(vec),1e-8);inc[sl]=0;stopped[sl]=True
  if s<680:
   err=(cmd-d.qpos[:u]).reshape(t,5);mask=(F[:t]>2.5)|(abs(err).max(axis=1)>.055)
   cmd.reshape(t,5)[mask]-=.2*err[mask];inc.reshape(t,5)[F[:t]>2.5]=0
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
def task(arg):
 t,o=arg;rows=[];h=o['shape']
 m,d=scene(t,o,'native');ctrls=[fixed(t,h),plan(m,d,t,o)]
 for res in ['native','equal']:
  if res=='equal':m,d=scene(t,o,res)
  for mode,ctrl in zip('AB',ctrls):
   rows.append(dict(t=t,shape=h,i=o['i'],seed=o['seed'],res=res,mode=mode,**sim(m,d,t,o,ctrl)))
 return rows
def batch(tag,N,seed,ts):
 path=out/f'{seed}.json'
 with Pool(22) as pool:
  if not path.exists():
   obj=pool.map(position,[sample(h,seed,i) for i in range(N) for h in shapes]);path.write_text(json.dumps(obj))
  obj=json.loads(path.read_text());assert len(obj)==N*4
  rows=[]
  for i,rs in enumerate(pool.imap_unordered(task,[(t,o) for o in obj for t in ts])):
   rows+=rs
   if i%100==0:print(tag,i,Counter(r['reason'] for r in rows))
  write(tag,sorted(rows,key=lambda r:tuple(r.values())[:6]))
  for t in ts:
   for k in 'AB':print(tag,t,k,Counter(r['reason'] for r in rows if r['t']==t and r['mode']==k and r['res']=='equal'))
if __name__=='__main__':
 for j,(N,seed) in enumerate([(16,2601),(64,2602),(200,2603)]):
  arg=sys.argv[1]
  if arg=='pilot' and j>0 or arg=='main' and j==0:continue
  batch(arg+str(N),N,seed,[4,6] if arg=='topo' else [5])

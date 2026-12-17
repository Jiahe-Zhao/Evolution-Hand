from morphlab.wtest import *
out=Path('results/wrapslow');out.mkdir(exist_ok=True)
import sys
def run(arg):
 n,shape,D,k=arg;m,d=model(n,shape,D);r=D/2
 x=r+[44,50,56,62][k%4];y=r+[13,17][k//4%2];pos=np.array([x,y,10])/1000;d.qpos[25:28]=pos
 opts=[(q,p,gap) for q,p,gap in poses(m,d) if gap>.15]
 fail=[n,shape,D,k,0,0,0,0,0,0,0,'init']
 if not opts:return fail
 q,p,gap=min(opts,key=lambda item:abs(item[2]-3)+.35*abs(item[1][0,0]-(x-r-14))+.25*abs(item[1][0,1]-y)+.22*abs(item[1][0,2]-2))
 d.qpos[20:25]=q;mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return fail
 start=d.qpos[:25].copy();goal=start.copy()
 for i in range(4):
  goal[5*i:5*i+5]=[.05,(1.5-i)*.04,1.3,1.48,.962]
 goal[20:]=[[.55,.1,0,.55,.45],[.1,.2,-.5,.35,.3],[.9,.1,.4,1,.6]][k//8%3]
 goal=np.clip(goal,*m.jnt_range.T[:,:25])
 peak=0;trace=[];f=np.empty(6);stops=np.zeros(5,bool);cmd=start.copy();inc=(goal-start)/680;scale=[.009,.017][k//24%2]
 for s in range(1280):
  if s<780:
   d.qpos[25:]=np.r_[pos,1,0,0,0];d.qvel[25:]=0
  if s<680:cmd+=inc
  d.ctrl[:]=cmd;mj.mj_step(m,d)
  forces=np.zeros(6)
  for j,c in enumerate(d.contact):
   if c.dist>=0:continue
   peak=max(peak,-1000*c.dist)
   if 19 not in c.geom:continue
   g=min(c.geom);mj.mj_contactForce(m,d,j,f)
   b=g//4
   if b<4 and g%4==0:b=5
   forces[b]+=f[0]
   if b<5 and not stops[b] and s<700:
    sl=slice(5*b,5*b+5);v=inc[sl].copy();cmd[sl]=d.qpos[sl]+scale*v/max(1e-6,np.linalg.norm(v));inc[sl]=0;stops[b]=True
  trace.append([*d.qpos,*forces,peak])
  if np.linalg.norm(d.qpos[25:28]-pos)>.04:break
 a=np.array(trace);mov=np.linalg.norm(a[780:,25:28]-pos,axis=1)*1000
 F=a[-100:,32:38];hits=(F[:,:4]>.01).sum(1);th=F[:,4].min();slip=mov.max();count=hits.min()
 reason='drop' if slip>10 else 'depth' if peak>.8 else 'thumb' if th<.01 else 'digits' if count<2 else 'ok'
 np.save(out/f'{n}{shape}{D}_{k}.npy',a.astype('f'))
 return [n,shape,D,k,int(reason=='ok'),peak,slip,count,th,F.sum(1).mean(),F[:,5].mean(),reason]
cases=[(n,h,D) for n in hands for h in ['sphere','cylinder'] for D in [30,50,70]]
if __name__=='__main__':
 with Pool(20) as pool,open(out/'runs.csv','w') as f:
  w=csv.writer(f);w.writerow('name shape mm trial pass peak_mm slip_mm fingers thumbMinN sumN palmN reason'.split())
  for row in pool.imap(run,[(*c,k) for k in range(int(sys.argv[1]) if len(sys.argv)>1 else 48) for c in cases]):w.writerow(row);f.flush()

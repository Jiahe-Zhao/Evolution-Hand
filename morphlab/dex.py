from morphlab.trial import *
from morphlab.pinch import dest
from morphlab.inhand import start,pick
from morphlab.cycle import handoff,transfer
from itertools import groupby
from pathlib import Path
out=folder/'final';out.mkdir(exist_ok=True)
def reverse(m,d,a):
 b=copy.copy(d);tr=[]
 for i in range(540):
  b.ctrl[:]=a[max(0,339-i),53:]
  mj.mj_step(m,b);F,peak=contact(m,b);tr.append([*b.qpos,*F,peak,*b.ctrl])
  if peak>.8:break
 return np.array(tr)
def metrics(a,ref):
 F=a[:,32:51];dx=(a[:,25:28]-ref[:3])*1000;dist=np.linalg.norm(dx,axis=1)
 r=Rotation.from_quat(np.roll(a[:,28:32],-1,axis=1))*Rotation.from_quat(np.roll(ref[3:],-1)).inv()
 u=r.apply([0,0,1]);tilt=np.degrees(np.arccos(np.clip(u[:,2],-1,1)))
 twist=np.degrees(np.unwrap(2*np.arctan2(r.as_quat()[:,2],r.as_quat()[:,3])))
 gap=max([0]+[len(list(group)) for k,group in groupby(F.sum(1)<.01) if k])
 fingers=np.stack([F[:,4*i+1:4*i+4].sum(1) for i in range(4)]+[F[:,16:].sum(1)],1)
 palm=F[:,[0,4,8,12]].sum(1)
 end=slice(-100,None)
 return dict(ms=len(a),peak=a[:,52].max(),dx=dx[end,0].mean(),maxshift=dist.max(),drift=np.linalg.norm(dx[end]-dx[-1],axis=1).max(),rotDrift=(r[end]*r[-1].inv()).magnitude().max()*57.29578,twist=twist[end].mean(),tilt=tilt[end].min(),maxTilt=tilt.max(),gap=gap,thumb=fingers[end,4].min(),fingers=(fingers[end,:4]>.01).sum(1).min(),palm=palm[end].min(),palmMax=palm[end].max(),tips=np.minimum(F[end,18],F[end][:,[3,7]].max(1)).min(),contacts=((fingers[end]>.01).sum(1)+(palm[end]>.01)).min())
def record(n,task,k,code,a,ref,T,extra=True,save=True):
 z=metrics(a,ref);ok=z['ms']==T and z['peak']<=.8 and z['gap']<=5 and z['drift']<3 and z['rotDrift']<10 and z['contacts']>=2 and extra
 if task=='in':ok=ok and z['dx']<=-10 and z['palm']>=.05 and z['thumb']>.01
 if task=='out':ok=ok and z['dx']>=10 and z['palmMax']<=.01 and z['tips']>.01
 if task=='turn':ok=ok and abs(z['twist'])>=40 and z['maxTilt']<=30 and z['maxshift']<=15
 if task=='flip':ok=ok and z['tilt']>=150 and z['maxshift']<=55
 if task=='swap':ok=ok and z['maxshift']<=10
 if n in hands and save:np.save(out/f'{n}_{task}_{k}_{code}.npy',a.astype('f'))
 return dict(name=n,task=task,trial=k,code=code,passed=int(ok),**z)
def idle(m,base,T,task):
 d=copy.copy(base);t=[]
 for i in range(T):
  mj.mj_step(m,d);F,peak=contact(m,d)
  t.append([*d.qpos,*F,peak,*d.ctrl])
  if F.sum()<.01:break
 return metrics(np.array(t),base.qpos[25:])
def job(arg):
 n,task,k=arg;rows=[]
 if task=='in':
  b=prep((n,k))
  if not b:return rows
  m,d,gs=b;ref=d.qpos[25:].copy()
  F,_=contact(m,d)
  if F[18]<=.01 or max(F[3],F[7])<=.01 or F[[0,4,8,12]].sum()>.01:return rows
  for i,(pitch,roll) in enumerate([(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)]):
   a,e=run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
   row=record(n,'in',k,i,a,ref,540);rows.append(row)
   if row['passed']:
    rev=reverse(m,e,a);back=record(n,'out',k,str(i)+'r',rev,e.qpos[25:],540);rows.append(back)
    if not back['passed']:
     for j,(z,w) in enumerate([(0,0),(0,-.6)]):
      backa,_=run(m,e,gs,np.array([0,0,w]),np.array([.016,.007,z]),320)
      back=record(n,'out',k,str(i)+'b'+str(j),backa,e.qpos[25:],520);rows.append(back)
      if back['passed']:break
    if back['passed']:break
 elif task=='swap':
  m,d,gs=start(n,'tripod',k)
  for i,(first,amp) in enumerate([(j,v) for j in (1,2) for v in [.001,.002,.004]]):
   a=handoff(m,d,gs,first,amp);before,overlap,after=transfer(a,first)
   rows.append(record(n,task,k,i,a,d.qpos[25:],900,before==80 and overlap>=30 and after==100))
 elif task=='turn':
  m,d,gs=start(n,'tip',k)
  for i,ang in enumerate([-1,1,-1.3,1.3]):
   a,e=run(m,d,gs,np.array([0,0,ang]),np.zeros(3),500)
   rows.append(record(n,task,k,i,a,d.qpos[25:],700))
 elif task.startswith('flip'):
  m,d,gs=start(n,task[4:],k)
  for i in ([5,9,29,26] if task=='fliptip' else [18,26,5,29]):
   v=np.random.default_rng(i).normal(size=3);v[2]*=2;v/=np.linalg.norm(v)
   a,b=run(m,d,gs,v*1.25,np.zeros(3),370,70)
   if len(a)<440 or a[:,52].max()>.8:continue
   c,e=run(m,b,gs,-v*3.3,np.zeros(3),630,200)
   row=record(n,'flip',k,task[4:]+str(i),c,b.qpos[25:],830,extra=metrics(a,d.qpos[25:])['gap']<=5)
   if row['passed']:
    null=idle(m,b,830,'flip')
    if null['tilt']>=150:row['passed']=0
   rows.append(row)
 if task in ['in','turn'] and any(r['passed'] for r in rows):
  ctrl=idle(m,d,540 if task=='in' else 700,task)
  for r in rows:
   if task=='turn' and abs(ctrl['twist'])>=40:r['passed']=0
   if task=='in' and ctrl['dx']<=-10 and ctrl['palm']>=.05:r['passed']=0
 return rows
def jobs(names):
 return [(n,'in',k) for n in names for k in [0,2,3,4,6,7,8,11,16,23]]+[(n,t,k) for n in names for t,h in [('turn','tip'),('swap','tripod'),('fliptip','tip'),('flippad','pad')] for k in pick(n,h)[:2]]
def batch(names,file):
 with Pool(22) as pool,open(out/file,'w') as f:
  w=None
  for rs in pool.imap_unordered(job,jobs(names)):
   if not rs:continue
   if not w:w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader()
   w.writerows(rs);f.flush()
if __name__=='__main__':
 batch(hands,'pilot.csv')
 batch([r['name'] for r in read('results/p2native/paths.csv') if r['name'] not in hands],'extra.csv')

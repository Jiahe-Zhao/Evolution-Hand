import numpy as np,mujoco as mj,csv,sys,itertools
from multiprocessing import Pool
from pathlib import Path
out=Path('results/independence');out.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(open(p)))
def write(p,a):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
pilot=['H00','S072','S027','S095']
names=[r['name'] for r in read('results/inhand/budget/byhand.csv')]
jobs=['single','async','isolate']
labels=['thumb','index','middle','ring','little']
# thumb first
idx=np.array([[23,24],[2,3],[7,8],[12,13],[17,18]])
tips=[18,3,7,11,15]
profiles=list(itertools.product([0,20],[0,.08],[0,-.18]))
def pulse(t,start,dur):
 x=np.clip((t-start)/dur,0,1);return np.sin(np.pi*x)**2
def build(task,valid):
 pairs=[(i,j) for i in range(5) for j in range(5) if abs(i-j)==1]
 if valid:pairs=pairs[::-1]
 events=[]
 if task=='single':
  for k,i in enumerate(range(4,-1,-1) if valid else range(5)):events.append((i,-1,250+720*k,550 if valid else 600))
 elif task=='async':
  for i in range(5):
   for j in range(2):events.append((i,-1,250+(4-i if valid else i)*125+j*1380, (800 if valid else 900)+i*45))
 else:
  for k,(i,j) in enumerate(pairs):events.append((i,j,250+k*1020+310,390 if valid else 440))
 t=np.arange(max(e[2]+e[3] for e in events)+(380 if task=='isolate' else 180))
 u=np.zeros((len(t),5))
 for i,j,s,l in events:
  u[:,i]+=pulse(t,s,l)
  if j>=0:
   x=np.minimum(np.clip((t-s+310)/190,0,1),np.clip((s+l+290-t)/190,0,1))
   u[:,j]+=.5*x*x*(3-2*x)
 return u,events
def simulate(n,task,p,valid=False):
 m=mj.MjModel.from_binary_path(f'results/wrap/{n}/T5.mjb');d=mj.MjData(m)
 u,events=build(task,valid);lead,spread,thumb=profiles[p]
 goal=u[:,:,None]*[.85,1.]
 cmd=np.zeros((len(u),25));cmd[:,idx]=goal;cmd[:,[4,9,14,19]]=u[:,1:]*.65
 cmd[:,20]=u[:,0]*.45;cmd[:,[1,6,11,16]]=spread*np.array([1,.33,-.33,-1]);cmd[:,20]+=thumb
 cmd=np.clip(cmd+lead*np.gradient(cmd,axis=0),*m.jnt_range.T)
 trace=np.zeros((len(u),42))
 mj.mj_forward(m,d);p0=max([0]+[-c.dist*1000 for c in d.contact])
 for k,c in enumerate(cmd):
  d.ctrl[:]=c;mj.mj_step(m,d)
  trace[k,:25]=d.qpos;trace[k,25:40]=d.geom_xpos[tips].ravel()*1000
  trace[k,40]=max([0]+[-c.dist*1000 for c in d.contact])
  trace[k,41]=sum(c.dist<0 and int(c.geom[0])//4!=int(c.geom[1])//4 for c in d.contact)
 q=trace[:,idx];flex=np.mean(q/[.85,1.],axis=2);pos=trace[:,25:40].reshape(-1,5,3)
 details=[]
 for i,j,s,l in events:
  e=s+l;win=slice(s,e+60);base=pos[s-25:s].mean(0)
  err=np.rad2deg(np.sqrt(np.mean((q[win,i]-goal[win,i])**2)))
  shift=np.linalg.norm(pos[win]-base,axis=2)
  idle=shift[:,[j] if j>=0 else [z for z in range(5) if z!=i]].max() if task!='async' else 0.
  hold=np.rad2deg(abs(q[win,j]-goal[win,j]).max()) if j>=0 else 0.
  rise=np.flatnonzero(flex[s:e,i]>=.5);lag=abs(rise[0]-l/4) if len(rise) else 999
  peak=flex[win,i].max();ret=np.rad2deg(abs(q[e+55:e+60,i]).max());pen=trace[win,40].max()
  ok=err<=5 and peak>=.9 and ret<=5 and idle<=3 and hold<=5 and pen<=.8 and (task!='async' or lag<=50)
  details.append(dict(name=n,task=task,profile=p,move=labels[i],hold=labels[j] if j>=0 else '-',start=s,rms=err,peak=peak,return_deg=ret,idle_mm=idle,hold_err=hold,lag_ms=lag,pen=pen,passed=int(ok)))
 def vals(key):return np.array([v[key] for v in details])
 pen=max(p0,max(trace[:,40]));ok=(pen<=.8 and vals('passed').all())
 row=dict(name=n,task=task,profile=p,passed=int(ok),events=sum(vals('passed')),total=len(details),rms=vals('rms').mean(),worst_rms=max(vals('rms')),peak_min=min(vals('peak')),idle_mm=max(vals('idle_mm')),hold_err=max(vals('hold_err')),lag_ms=max(vals('lag_ms')),return_deg=max(vals('return_deg')),pen=pen,initial=p0,contact_ms=sum(trace[:,41]>0),lateral_deg=m.jnt_range[1,1]*180/np.pi)
 return row,details,trace,u
def case(arg):
 n,task=arg;search=[simulate(n,task,p)[0] for p in range(len(profiles))]
 def score(r):return (r['passed'],int(r['pen']<=.8),r['events'],-(r['rms']+r['idle_mm']+r['hold_err']*.5+max(0,r['pen']-.8)*10))
 best=max(search,key=score);r,ev,a,u=simulate(n,task,best['profile'],True)
 if n in pilot:np.savez_compressed(out/f'{n}_{task}.npz',a=a,u=u)
 return search,r,ev
if __name__=='__main__':
 tag=sys.argv[1];group=pilot if tag=='pilot' else [n for n in names if n not in pilot]
 with Pool(22) as pool:
  res=list(pool.imap_unordered(case,[(n,t) for n in group for t in jobs]))
 for i,k in enumerate(['search','validation','events']):write(out/f'{tag}_{k}.csv',[z for a in res for z in ([a[i]] if i==1 else a[i])])
 for a,r,e in sorted(res,key=lambda x:(x[1]['name'],x[1]['task'])):
  print(*[round(r[k],3) if isinstance(r[k],float) else r[k] for k in ['name','task','profile','passed','events','rms','idle_mm','hold_err','lag_ms','pen']])

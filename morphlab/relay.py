import morphlab.cross as c
from morphlab.cross import D,copy,np,csv,out,Pool,mj
import sys
dest=out/'relay';dest.mkdir(exist_ok=True)
jobs={(r['name'],r['policy'],int(r['trial']),int(r['code'][0])):float(r['dx']) for r in csv.DictReader(open(out/'balanced.csv')) if r['policy'] in ['25','29a'] and r['task']=='out' and r['code'].endswith('r')}
def init(arg):
 n,p,k,i=arg;c.hand=n;c.policy=p
 m,d,gs=D.prep((n,k))
 pitch,roll=[(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)][i]
 a,e=D.run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
 assert D.record(n,'in',k,i,a,d.qpos[25:],540,save=False)['passed']
 return m,a,e
def probe(arg):
 m,a,e=init(arg);tr=D.reverse(m,e,a)
 assert abs(D.metrics(tr,e.qpos[25:])['dx']-jobs[arg])<1e-5
 seq=[]
 for j in [0,100,200,300,439,539]:
  F=tr[j,32:51];seq.append([*np.round((tr[j,25:28]-e.qpos[25:28])*1000,1),*np.round(F[[18,3,7,2,6]],2),round(F[[0,4,8,12]].sum(),2)])
 return [list(arg)+[j]+v for j,v in enumerate(seq)]
if __name__=='__main__' and sys.argv[1]=='probe':
 with Pool(20) as pool,open(dest/'probe.csv','w') as f:
  for rows in pool.imap(probe,[x for x in jobs if x[2]<24]):csv.writer(f).writerows(rows)
def sim(m,a,e,arg,par):
 n,p,k,i=arg
 x,y,z,N,lead,rot,mode=par
 b=copy.copy(e);tr=[];ref=e.qpos[25:];F,_=D.contact(m,b)
 gs=[18,3 if F[3]>=F[7] else 7] if mode==3 else [18,3,7] if mode in [1,4] or (mode==0 and k%2) else [18,7 if mode==2 else 3]
 T=340
 for s in range(540):
  if s%5==0 and s<T:
   t=s/T;scale=6*t*(1-t)*5/T
   v=np.array([x,y,z])*.001
   err=ref[:3]+v*(3-2*t)*t*t-b.qpos[25:28]
   vel=v*scale+np.clip(err*.035,-.0003,.0003)
   for g,(sl,J,u,gap) in zip(gs,D.vecs(m,b,gs)):
    target=N if g==18 or len(gs)==2 or mode==4 else N*.65
    corr=np.clip((target-F[g])*.00038+max(0,gap)*.22,-.00035,.001)
    dp=vel+np.cross([0,0,rot*scale],-u*.025)+corr*u
    if g!=18:dp[0]+=lead*.001*scale*(1-2*t)
    delta=J.T@np.linalg.solve(J@J.T+np.eye(3)*.000009,dp)
    b.ctrl[sl]=np.clip(b.ctrl[sl]+np.clip(delta,-.04,.04),*m.jnt_range[sl].T)
  c.adapter.mj_step(m,b);F,peak=D.contact(m,b);tr.append([*b.qpos,*F,peak,*b.ctrl])
  if peak>.8 or np.linalg.norm(b.qpos[25:28]-ref[:3])>.09:break
 return np.array(tr)
def sync(m,a,e,arg,par):
 x,y,z,squeeze,lead,mode=par
 b=copy.copy(e);tr=[];F,_=D.contact(m,b)
 primary=3 if F[3]>=F[7] else 7
 gs=[18,primary] if mode==0 else [18,3,7]
 prev=np.zeros(25);off=np.zeros(25)
 for s in range(540):
  if s%10==0 and s<=340:
   prev=off.copy()
   for g,(sl,J,u,gap) in zip(gs,D.vecs(m,b,gs)):
    t=np.clip((s+(lead if g!=18 else 0))/290,0,1);w=t*t*(3-2*t)
    pressure=squeeze*min(1,s/80)
    if g!=18 and g!=primary:pressure+=min(max(gap*1000,0),8)*w
    dp=(np.array([6 if g==18 else x,y,z])*w+pressure*u)*.001
    off[sl]=np.clip(J.T@np.linalg.solve(J@J.T+np.eye(3)*.000025,dp),-.18,.18)
  w=min(1,(s%10+1)/10) if s<350 else 1
  b.ctrl[:]=np.clip(a[max(0,339-s),53:]+prev*(1-w)+off*w,*m.jnt_range[:25].T)
  c.adapter.mj_step(m,b);F,peak=D.contact(m,b);tr.append([*b.qpos,*F,peak,*b.ctrl])
  if peak>.8:break
 return np.array(tr)
def evaluate(arg):
 m,a,e=init(arg);n,p,k,i=arg;rows=[]
 for j,par in enumerate(params):
  if phase in ["valid","roles","equal"]:
   fn,param=par
   tr=fn(m,a,e,arg,param)
  else:tr=(sync if phase=="sync" else sim)(m,a,e,arg,par)
  r=D.record(n,'out',k,str(i)+'r',tr,e.qpos[25:],540,save=False)
  f=tr[:,32:51];tip=f[:,[18,3,7]]>.01
  rows.append(dict(policy=p,id=j,**r,idx=int(tip[-100:,1].all()),mid=int(tip[-100:,2].all()),both=int(tip[-100:,1:].all()),overlap=int((tip[:,0]&tip[:,1:].any(1)).sum()),peakN=f[:,:19].sum(1).max()))
 return rows
if __name__=='__main__' and sys.argv[1]!='probe':
 phase=sys.argv[1]
 params=[(16,y,z,N,lead,rot,mode) for y in [0,7] for z in [0,5] for N in [.65,1.35] for lead,rot in [(0,0),(6,0),(-6,0),(0,-.45)] for mode in [0,1]]
 if phase=="roll":params=[(18,y,z,N,lead,rot,3) for y in [-7,2] for z in [-5,3] for N in [.45,.95] for lead in [-8,5] for rot in [-.25,0,.35,.7]]
 if phase=="sync":params=[(x,y,z,N,lead,mode) for x in [4,10] for y,z in [(0,0),(4,4),(-4,4),(0,7)] for N in [1,3] for lead in [-60,60] for mode in [0,1]]
 pick=[q for q in jobs if q[2]<24 and (q[0],('25' if q[1]=='29a' else '29a'),*q[2:]) in jobs]
 if phase in ['valid','roles','equal']:
  import json
  search=params
  roll=[(18,y,z,N,lead,rot,3) for y in [-7,2] for z in [-5,3] for N in [.45,.95] for lead in [-8,5] for rot in [-.25,0,.35,.7]]
  syncgrid=[(x,y,z,N,lead,mode) for x in [4,10] for y,z in [(0,0),(4,4),(-4,4),(0,7)] for N in [1,3] for lead in [-60,60] for mode in [0,1]]
  grids={'search':search,'sync':syncgrid,'roll':roll}
  params=[(sync if key=='sync' else sim,grids[key][i]) for key,i in json.load(open(dest/'frozen.json'))]
  if phase=='roles':params=[(sim,par[:-1]+(mode,)) for fn,par in params for mode in [-1,2,1]]
  if phase=="equal":params=[(sim,par[:-1]+(4,)) for fn,par in params]
  pick=list(jobs)
 with Pool(22) as pool,open(dest/(phase+'.csv'),'w') as f:
  w=None
  for rs in pool.imap_unordered(evaluate,pick):
   if not w:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader()
   w.writerows(rs);f.flush()

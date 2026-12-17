import morphlab.cross as c
from morphlab.cross import D,E,Pool,copy,csv,np,mj,inspect
from morphlab import relay
from pathlib import Path
import sys
out=Path('results/p2close')
get0=E.get
source=inspect.getsource(E.plan)
def setup(n,p,diam):
 c.hand=n;c.policy=p
 if diam==50:E.get=get0
 else:
  E.get=lambda n:(c.build(n,'25',diam),get0(n)[1])
 exec(source.replace('25.7)',str(diam/2+.7)+')'),vars(E))
pars=[(18,-7,-5,.45,5,0,-1),(18,2,-5,.45,5,0,-1),(16,0,0,.65,0,0,-1)]
modes=['index','assist','pre','handoff']
def simulate(m,e,mode,par):
 x,y,z,N,lead,_,_=par
 b=copy.copy(e);tr=[];qs=[];ref=e.qpos[25:];F,_=D.contact(m,b)
 delay=80 if mode in ['pre','handoff'] else 0
 for s in range(540):
  if s%5==0 and s<340:
   t=max(0,s-delay)/(340-delay);scale=6*t*(1-t)*5/(340-delay)
   v=np.array([x,y,z])*.001
   vel=v*scale+np.clip((ref[:3]+v*(3-2*t)*t*t-b.qpos[25:28])*.035,-.0003,.0003)
   gs=[18,3] if mode=='index' or (mode=='assist' and s<135) else [18,3,7]
   for g,(sl,J,u,gap) in zip(gs,D.vecs(m,b,gs)):
    target=N
    if g==7:target=.23 if mode=='assist' else .34
    if mode=='handoff':
     w=np.clip((s-110)/105,0,1)
     if g==3:target=N*(.4+.6*w)
     if g==7:target=N*(1-w)-.25*w
    corr=np.clip((target-F[g])*.00038+max(0,gap)*(.22 if target>0 else 0),-.00035,.001)
    dp=vel+corr*u
    if g!=18:dp[0]+=lead*.001*scale*(1-2*t)
    delta=J.T@np.linalg.solve(J@J.T+np.eye(3)*.000009,dp)
    b.ctrl[sl]=np.clip(b.ctrl[sl]+np.clip(delta,-.04,.04),*m.jnt_range[sl].T)
  c.adapter.mj_step(m,b);F,peak=D.contact(m,b);tr.append([*b.qpos,*F,peak,*b.ctrl]);qs.append(b.d.qpos.copy())
  if peak>.8 or np.linalg.norm(b.qpos[25:28]-ref[:3])>.09:break
 return np.array(tr),np.array(qs)
def test(arg):
 n,p,diam,k,ii=arg;setup(n,p,diam)
 b=D.prep((n,k));rows=[];cases=[]
 if b:
  m,d,gs=b;F,_=D.contact(m,d)
  assert abs(m.geom_size[19,0]*2000-diam)<.01 and abs(d.M.body_mass[-1]-.012)<1e-7
  if F[18]<=.01 or max(F[3],F[7])<=.01 or F[[0,4,8,12]].sum()>.01:b=None
 if b:
  idle=D.idle(m,d,540,'in')
 for i in ii:
  key=dict(name=n,policy=p,diam=diam,k=k,i=i);case=dict(**key,start=int(bool(b)),inside=0);cases.append(case)
  if not b:continue
  pitch,roll=[(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)][i]
  a,e=D.run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
  if not D.record(n,'in',k,i,a,d.qpos[25:],540,save=False)['passed'] or (idle['dx']<=-10 and idle['palm']>=.05):continue
  case['inside']=1
  for mode in modes:
   for j,par in enumerate(pars):
    tr,qs=simulate(m,e,mode,par)
    r=D.record(n,'out',k,str(i)+'r',tr,e.qpos[25:],540,save=False)
    idx=tr[:,35]>.01;mid=tr[:,39]>.01
    rows.append(dict(**key,mode=mode,j=j,pre80=int(len(tr)>=80 and mid[60:80].all()),simul=int((idx&mid).sum()),endI=int(idx[-100:].all()),endM=int(mid[-100:].all()),transfer=int(len(tr)==540 and mid[60:80].all() and (idx&mid).sum()>=10 and idx[-100:].all() and not mid[-100:].any()),**{u:v for u,v in r.items() if u not in ['name','trial','task','code']}))
 return cases,rows
if __name__=='__main__':
 phase=sys.argv[1]
 if phase=='old':jobs=[(n,p,50,k,[i]) for n,p,k,i in relay.jobs]
 else:jobs=[('CloseV'+str(i),p,diam,k,range(5)) for i in range(4) for diam in [46,50,54] for k in range(410,422) for p in ['25','29a']]
 with Pool(22) as pool,open(out/(phase+'.csv'),'w') as f,open(out/(phase+'cases.csv'),'w') as h:
  w=[None,None]
  for z in pool.imap_unordered(test,jobs):
   for j,(file,rs) in enumerate(zip([h,f],z)):
    if not rs:continue
    if not w[j]:w[j]=csv.DictWriter(file,fieldnames=rs[0]);w[j].writeheader()
    w[j].writerows(rs);file.flush()

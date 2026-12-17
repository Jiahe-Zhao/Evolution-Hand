from morphlab.grid72 import *
from morphlab.phased import early
out=folder/'phaseB';out.mkdir(exist_ok=True);b.out=out
subjects=['S072','W7213']
def relax(m,d,F,adjust,limit):
 J=np.zeros((3,m.nv));pt=np.zeros(6)
 for ids,sl in [([1,2,3],slice(0,5)),([5,6,7],slice(5,10)),([16,17,18],slice(20,25))]:
  g=ids[np.argmax(F[ids])];force=sum(F[ids])
  if force<limit:continue
  c=min((c for c in d.contact if 19 in c.geom and g in c.geom),key=lambda z:z.dist,default=None)
  if c is None:continue
  u=c.frame[:3]*(1 if c.geom[0]==g else -1)
  mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[g]);v=J[:,sl].T@u
  adjust[sl]-=v*min(.00016,.000016*(force-limit))/(v@v+1e-7)

def go(arg):
 n,idx,seed=arg;case=(n,5,-2);base=beams[n][idx][0];m,_,_,x,y,ref,N=init(case)
 d=copy.copy(base);ctrl=d.ctrl.copy();rng=np.random.default_rng(seed)
 delta=np.zeros(25);q=rng.normal(size=3);q/=np.linalg.norm(q)
 axis=np.cross(N,d.geom_xmat[19].reshape(3,3)[:,2]);axis/=np.linalg.norm(axis)
 w=(axis+rng.normal(size=3)*.8)*rng.uniform(.1,.85 if seed<5000 else .48);shift=q*rng.uniform(.001,.011 if seed<5000 else .006)
 F,_=contact(m,d)
 for ids in [[1,2,3],[5,6,7],[16,17,18]]:
  g=ids[np.argmax(F[ids])]
  if F[g]<.01:continue
  sl,J,u,gap=vecs(m,d,[g])[0]
  dist=np.empty(6);mj.mj_geomDistance(m,d,g,19,.1,dist)
  dp=shift+np.cross(w,dist[:3]-d.qpos[25:28])+rng.uniform(-.001,.002 if seed<5000 else .0007)*u
  delta[sl]=J.T@np.linalg.solve(J@J.T+np.eye(3)*.000015,dp)
 delta+=rng.normal(size=25)*.016 if seed<5000 else .007
 delta[10:20]=0;end=np.clip(ctrl+delta,*m.jnt_range[:25].T);a=[]
 adjust=np.zeros(25);limit=[2.5,5,8,1000][(seed%1000//3)%4]
 h=seed%1000
 if h<12 and len(old[n])>=2340+420*(seed//1000+1):
  k=2340+420*(seed//1000)
  u=old[n][k+419,53:];v=old[n][k-1,53:]
  end=np.clip(u+(ctrl-v)*[0,1,.6,.95][h//3],*m.jnt_range[:25].T)
  limit=[1000,6,3,10][h//3]
 for s in range(420):
  if s%5==0 and s<300:relax(m,d,F,adjust,limit)
  t=min(1,s/250);d.ctrl[:]=np.clip(ctrl+(end-ctrl)*t*t*(3-2*t)+adjust,*m.jnt_range[:25].T);mj.mj_step(m,d);F,p=contact(m,d)
  if p>.8 or F.sum()<.01 or np.linalg.norm(d.qpos[25:28]-ref[:3])>.055:return
  a.append([*d.qpos,*F,p,*d.ctrl])
 a=np.array(a);r=record(case[0],'disc',0,seed,a,ref,420,save=False)
 if not r['passed']:return
 tilt=np.degrees(np.arccos(np.clip(Rotation.from_quat(np.roll(a[-100:,28:32],-1,axis=1)).as_matrix()[:,:,2]@N,-1,1)))
 return min(tilt),seed,a,d.qpos.copy()
def replay(m,b,a):
 d=copy.copy(b)
 for v in a:
  d.ctrl[:]=v[53:];mj.mj_step(m,d)
 assert np.max(abs(d.qpos-a[-1,:32]))<1e-9
 return d
if __name__=='__main__':
 beams={};hist={};best={};old={};log=[]
 for n in subjects:
  case=(n,5,-2);old[n]=np.load(root/(n+'.npy'))
  rows=[r for r in read(out/'early.csv') if r['name']==n and int(r['stable'])*int(r['return_swap']) and float(r['tilt'])>=60]
  row=min(rows,key=lambda r:float(r['loss_ms']))
  d,a,_=early((n,int(row['code'])))
  beams[n]=[(d,a,row['code'])];hist[n]=[];best[n]=measure(case,row['code'],a)
  np.save(out/(n+'.npy'),a)
 for step in range(16):
  with Pool(20) as pool:
   results=pool.map(go,[(n,j%len(beams[n]),step*1000+j) for n in subjects for j in range(48)],chunksize=1)
  for i,n in enumerate(subjects):
   case=(n,5,-2);m=init(case)[0];opts=[]
   for j,res in enumerate(results[i*48:i*48+48]):
    if res is None:continue
    angle,seed,z,_=res;b,t,c=beams[n][j%len(beams[n])];tr=np.vstack([t,z]);code=c+'-'+str(seed)
    r=measure(case,code,tr)
    if not r['stable']:continue
    r['late']=tr[2340:,32:51].sum(1).max();r['step']=step;hist[n].append(r)
    peak=r['peak_N'];late=r['late']
    if (r['passed'],int(peak<=(26.21 if i==0 else 65.71)),angle-.08*late)>(best[n]['passed'],int(best[n]['peak_N']<=(26.21 if i==0 else 65.71)),best[n]['tilt']-.08*best[n].get('late',0)):
     best[n]=r;np.save(out/(n+'.npy'),tr)
    opts.append((angle,late,b,z,tr,code,seed%1000))
   if opts:
    beam=[]
    for penalty in [0,.22,.75]:
     if not opts:break
     ix=max(range(len(opts)),key=lambda j:opts[j][0]-penalty*max(0,opts[j][1]-8))
     if penalty==0 and step<8:
      ix=next((j for j,v in enumerate(opts) if v[-1]==0 and v[0]>=max(q[0] for q in opts)-20),ix)
     ang,pk,b,z,tr,c,_=opts.pop(ix);beam.append((replay(m,b,z),tr,c))
    beams[n]=beam
   print(n,step,len(results),len(beam) if hist[n] else 0,round(best[n]['tilt'],2),round(best[n]['peak_N'],2),len(hist[n]),flush=True)
   if hist[n]:write(n+'.csv',hist[n])
  write('best.csv',list(best.values())) if all('late' in r for r in best.values()) else None

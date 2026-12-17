from morphlab.budget import *
def go(arg):
 case,base,seed=arg;m,_,_,x,y,ref,N=init(case)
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
 for s in range(420):
  t=min(1,s/250);d.ctrl[:]=ctrl+(end-ctrl)*t*t*(3-2*t);mj.mj_step(m,d);F,p=contact(m,d)
  if p>.8 or F.sum()<.01 or np.linalg.norm(d.qpos[25:28]-ref[:3])>.055:return
  a.append([*d.qpos,*F,p,*d.ctrl])
 a=np.array(a);r=record(case[0],'disc',0,seed,a,ref,420,save=False)
 if not r['passed']:return
 tilt=np.degrees(np.arccos(np.clip(Rotation.from_quat(np.roll(a[-100:,28:32],-1,axis=1)).as_matrix()[:,:,2]@N,-1,1)))
 return min(tilt),seed,d,a
def extend(n):
 f=[r for r in firstrows if r['name']==n and int(r['stable'])*int(r['return_swap'])]
 if not f:return n,0
 row=max(f,key=lambda r:float(r['tilt']))
 case=(n,int(row['trial']),int(row['j']));rr.cases=[case];d,a=trial((0,int(row['code'])),2)
 best=measure(case,row['code'],a);assert abs(best['tilt']-float(row['tilt']))<1e-6
 np.save(out/(n+'.npy'),a);beam=[(d,a,row['code'])];history=[best];counts=[]
 for step in range(16):
  opts=[]
  for j in range(48):
   b,t,c=beam[j%len(beam)]
   result=go((case,b,step*1000+j))
   if result:
    tilt,seed,e,z=result;opts.append((tilt,seed,e,z,t,c))
  counts.append(len(opts))
  if opts:
   beam=[]
   for tilt,seed,e,z,t,c in sorted(opts,reverse=True)[:3]:
    tr=np.vstack([t,z]);code=c+'-'+str(seed);r=measure(case,code,tr)
    if not r['stable']:continue
    beam.append((e,tr,code));history.append(r)
    if r['tilt']>best['tilt']:best=r;np.save(out/(n+'.npy'),tr)
   assert beam
 write(n+'.csv',history)
 return n,round(best['tilt'],2),counts
if __name__=='__main__':
 firstrows=read(out/'first.csv')
 assert len(firstrows)==36*32,len(firstrows)
 with Pool(22) as pool:
  for x in pool.imap_unordered(extend,sorted([n for n in names if starts[n]],key=lambda n:-max([float(r['tilt']) for r in firstrows if r['name']==n and int(r['stable'])*int(r['return_swap'])]+[0]))):print(*x,flush=True)

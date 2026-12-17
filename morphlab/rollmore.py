from morphlab.rolling import *
def go(arg):
 ci,idx,seed=arg;case=cases[ci];m,_,_,x,y,ref,N=init(case)
 d=copy.copy(bases[ci][idx]);ctrl=d.ctrl.copy();rng=np.random.default_rng(seed)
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
 return min(tilt),idx,seed
if __name__=='__main__':
 bases=[];tracks=[];paths=[]
 for i,k in enumerate([457,336,490]):
  d,a=trial((i,k),2);bases.append([d]);tracks.append([a]);paths.append([str(k)])
 for step in range(16):
  with Pool(23) as pool:
   results=pool.map(go,[(i,j%len(bases[i]),step*1000+j) for i in range(3) for j in range(120)],chunksize=3)
  for i in range(3):
   m,*_,ref,N=init(cases[i]);new=[];arr=[];seq=[]
   for t,j,seed in sorted(filter(None,results[i*120:i*120+120]),reverse=True)[:3]:
    global_d=copy.copy(bases[i][j])
    import inspect
    src=inspect.getsource(go).replace("def go","def replay").replace("return min(tilt),idx,seed","return d,a")
    exec(src);d,a=replay((i,j,seed));new.append(d);arr.append(np.vstack([tracks[i][j],a]));seq.append(paths[i][j]+'-'+str(seed))
   if new:
    bases[i]=new;tracks[i]=arr;paths[i]=seq
    r=evaluate(cases[i],seq[0],arr[0],ref,N)
    print(i,step,seq[0],r['stable'],r['return_swap'],r['tilt'],flush=True)
    np.save(out/f'more{i}_{step}',arr[0])

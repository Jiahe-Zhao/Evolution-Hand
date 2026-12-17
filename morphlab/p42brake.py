from morphlab.p42two import *
def execute(m,o,plan,c):
 u=m.nu;d=mj.MjData(m);start,ids,base,opt,feas=plan
 q,dirs,k,num,ok=base if c==1 else opt
 mg=o['mass']*.00981;p=np.array(o['pos'][:3]);obj=m.ngeom-1
 d.qpos[:u]=start;d.qpos[u:]=o['pos'];d.ctrl[:]=start
 target=2*mg/o['mu'];force=np.full(len(dirs),target);w=np.zeros(6);peak=slip=drift=contact=changes=0
 filt=np.zeros(len(dirs));deep=np.zeros(len(dirs));cap=target
 if c==4:force[:]=.85*cap
 for i in range(1200):
  if i<700:d.qpos[u:]=o['pos'];d.qvel[u:]=0
  if i<=600 or c>=3 and i%5==0:
   a=min(i/600,1);d.ctrl[:]=np.clip(start+(q-start)*a+(force@dirs)*max(0,10*a-9),*m.jnt_range[:u].T)
  mj.mj_step(m,d);sense=np.zeros(len(dirs));normal=0
  for j,ctc in enumerate(d.contact):
   if ctc.dist>=0:continue
   peak=max(peak,-1000*ctc.dist)
   if obj in ctc.geom:
    mj.mj_contactForce(m,d,j,w);normal+=w[0];l=ids[ctc.geom.sum()-obj]
    if l>=0:
     sense[l]+=w[0]
     if c==4:deep[l]=max(deep[l],-1000*ctc.dist)
  if c==4:
   filt+=.18*(sense-filt)
   if i>=590 and i%5==4:
    inc=np.clip(.04*(cap-filt),-.5,.16)
    risk=deep>.42
    inc[risk]=np.minimum(inc[risk],-.04-1.7*(deep[risk]-.42))
    force=np.clip(force+inc,.1,2.5*cap)
    deep[:]=0;changes+=int(np.any(abs((force-cap)@dirs)>1e-7))
  if c==3 and i>=600 and i%5==4:
   force=np.clip(force+.04*(target-sense),.1,2.5*target);changes+=int(np.any(abs((force-target)@dirs)>1e-6))
  if i>=700:slip=max(slip,1000*np.linalg.norm(d.qpos[u:u+3]-p))
  if i==1099:last=d.qpos[u:u+3].copy()
  if i>=1100:contact+=normal>.01;drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-last))
  if peak>.8 or slip>10:break
 assert np.isfinite(d.qpos).all() and not any(v.number for v in d.warning)
 stable=int(i==1199 and peak<=.8 and slip<=10 and drift<=1 and contact>=90)
 mask=''.join(str(branch(m._address,b._address,j,mg,o['D'],p.ctypes.data)) for j in range(9) for b in [copy.copy(d)]) if stable else '000000000'
 return dict(valid=1,feasible=int(feas>0),solutions=feas,chosen=k,touches=num,balanced=ok,stable=stable,mask=mask,all9=int(mask=='111111111'),depth=peak,slip=slip,drift=drift,contact=int(contact),updates=changes,stop=i)
def bt(item):
 name,r,o,plans=item;m=model(name,o);rows=[];cache={}
 for n,p in zip([12,48,192],plans):
  k=p[3][2]
  if k not in cache:cache[k]=execute(m,o,p,4)
  rows.append(dict(name=name,rep=r,h=o['shape'],i=o['i'],budget=n,mode=5,**dict(cache[k],solutions=p[-1],feasible=int(p[-1]>0))))
 return rows
if __name__=='__main__':
 with Pool(6) as pool:
  for r in (1,2,3):
   for i in range(0,200,10):
    f=out/f'bank{r}_{i}.pkl';dest=out/f'brake{r}_{i}.csv'
    if dest.exists():continue
    while not f.exists():time.sleep(4)
    rows=sum(pool.map(bt,pickle.loads(f.read_bytes()),chunksize=1),[])
    with open(dest.with_suffix('.tmp'),'w') as fp:
     w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    dest.with_suffix('.tmp').replace(dest);print(r,i,len(rows),time.ctime(),flush=True)

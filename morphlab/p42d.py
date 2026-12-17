from morphlab.p42brake import *
out=Path("results/p42d")
def paths(m,o,rng):
 z=schema(m);u=m.nu;z['thumb']=[j for j in z['thumb'] if j<u];d=mj.MjData(m);obj=m.ngeom-1;d.qpos[u:]=o['pos'];start=np.zeros(u);start[-5:]=[-.55,.05,0,0,0]
 groups=[ [i]+b for i,b in zip(z['spread'],z['bend'])]+[z['thumb']]
 gs=[[m.geom(f'd{i}_{j}').id for j in range(len(b))] for i,b in enumerate(z['bend'])]+[[obj-3,obj-2,obj-1]]
 ids=np.full(m.ngeom,-1)
 for i,g in enumerate(gs):ids[g]=i
 d.qpos[:u]=start;mj.mj_forward(m,d)
 assert not any(c.dist<0 for c in d.contact)
 mg=o['mass']*.00981;best=-1e6;feas=0
 for k in range(384):
  end=start.copy()
  end[-5:]=[.68,.47,.75,1.2,1.] if not k else rng.uniform([.35,.1,-.1,.45,.3],[.94,.71,1.48,1.49,1.49])
  for j,b in enumerate(z['bend']):
   end[b]=np.minimum(m.jnt_range[b,1],(3.95/len(b))*(rng.uniform(.55,1.55,len(b)) if k else 1))
   if k:end[z['spread'][j]]=rng.uniform(-.07,.07)
  # march until first object contact on each chain, then bisect
  q=start.copy();delta=end-start;active=set(range(len(gs)));blocked=set()
  for step in range(1,17):
   for j in active:q[groups[j]]=start[groups[j]]+delta[groups[j]]*step/16
   d.qpos[:u]=q;mj.mj_fwdPosition(m,d)
   hits=set()
   for c in d.contact:
    if c.dist>=0:continue
    hits.update(ids[g] for g in c.geom if ids[g] in active)
   for j in hits:
    idx=groups[j];a,b=(step-1)/16,step/16
    for _ in range(10):
     mid=(a+b)/2;d.qpos[idx]=start[idx]+mid*delta[idx];mj.mj_fwdPosition(m,d)
     if any(c.dist<0 and j in ids[c.geom] for c in d.contact):b=mid
     else:a=mid
    q[idx]=start[idx]+a*delta[idx];d.qpos[idx]=q[idx]
   active-=hits
   if not active:break
  d.qpos[:u]=q;mj.mj_forward(m,d)
  depth=max([0]+[-c.dist for c in d.contact]);A=[];J=[];directions=np.zeros((len(gs),u));touch=[]
  for j,g in enumerate(gs):
   w=np.zeros(6);dist,geom=min((mj.mj_geomDistance(m,d,l,obj,.2,None),l) for l in g)
   if dist>.00005:continue
   mj.mj_geomDistance(m,d,geom,obj,.2,w);n=w[3:]-w[:3]
   if np.linalg.norm(n)<1e-10:continue
   n/=np.linalg.norm(n);p=w[3:];t=np.cross(n,np.eye(3)[np.argmin(abs(n))]);t/=np.linalg.norm(t);v=np.cross(n,t)
   jac=np.zeros((3,m.nv));mj.mj_jac(m,d,jac,None,p,m.geom_bodyid[geom]);jac=jac[:,:u]
   directions[j]=jac.T@n/4;touch.append(j)
   for a in np.arange(8)*np.pi/4:
    b=n+o['mu']*(t*np.cos(a)+v*np.sin(a));A.append(np.r_[b,np.cross(p-d.xipos[-1],b)*40]);J.append(jac.T@b)
  ok=False;cost=100.
  if depth<1e-8 and len(touch)>=2:
   B=np.array(J).T;bias=d.qfrc_bias[:u];lim=m.actuator_forcerange[:,1]
   sol=linprog(np.ones(len(A)),A_ub=np.vstack([B,-B]),b_ub=np.r_[lim-bias,lim+bias],A_eq=np.array(A).T,b_eq=[0,0,mg,0,0,0],method='highs')
   if sol.success:ok=True;cost=sol.fun/mg;feas+=1
  score=100*ok+len(touch)+2*(len(gs)-1 in touch)-min(cost,30)*.25-depth*1e5
  item=(q,directions,k,len(touch),int(ok))
  if k==0:base=item
  if score>best:best=score;opt=item
  yield score,(start,ids,base,item,feas)
def preview(m,o,plan,c):
 u=m.nu;d=mj.MjData(m);start,ids,base,opt,feas=plan
 q,dirs,k,num,ok=base if c==1 else opt
 mg=o['mass']*.00981;p=np.array(o['pos'][:3]);obj=m.ngeom-1
 d.qpos[:u]=start;d.qpos[u:]=o['pos'];d.ctrl[:]=start
 target=2*mg/o['mu'];force=np.full(len(dirs),target);w=np.zeros(6);peak=slip=drift=contact=changes=0
 filt=np.zeros(len(dirs));deep=np.zeros(len(dirs));cap=target
 if c==4:force[:]=.85*cap
 for i in range(820):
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
  if i==769:midpoint=d.qpos[u:u+3].copy()
  if i>=770:drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-midpoint));contact+=int(normal>.01)
  if i==1099:last=d.qpos[u:u+3].copy()
  if i>=1100:contact+=normal>.01;drift=max(drift,1000*np.linalg.norm(d.qpos[u:u+3]-last))
  if peak>.8 or slip>10:break
 assert np.isfinite(d.qpos).all() and not any(v.number for v in d.warning)

 fail=int(peak>.8 or slip>10)
 spin=np.linalg.norm(d.qvel[-3:])
 risk=1000*fail+(820-i-1)*fail+slip+5*drift+.25*spin+2*max(0,peak-.42)+.1*(50-contact)
 return dict(risk=risk,earlyfail=fail,move=slip,tail=drift,omega=spin,peak=peak,loaded=contact)
hands=['H64','H63','H54','H32','H44','H21']
def task(args):
 name,r,o=args
 m=model(name,o)
 rng=np.random.default_rng([423,r,o['i'],shapes.index(o['shape'])])
 plans={};scores={};old={};best=-1e9;block=-1e9;alt=None;attempts=0;pool=[]
 for score,p in paths(m,o,rng):
  k=p[3][2];plans[k]=p;scores[k]=score
  if score>best:best=score;winner=k
  if name=='H21' and alt is None and p[3][3]==2 and attempts<(4 if k<12 else 10 if k<48 else 20):
   attempts+=1;res=refine(m,o,p)
   if res:
    alt=k+384;plans[alt]=res[0];scores[alt]=100
  if k+1 in (12,48,192,384):
   old[k+1]=winner if alt is None else alt
  if k<192:
   if score>block:block=score;top=k
   if k%48==47:pool.append(top);block=-1e9
 archive=list(dict.fromkeys([old[192],old[48],old[12]]))
 short=list(dict.fromkeys(archive+pool))
 candidates=list(dict.fromkeys(short+[old[384]]))
 pred={k:preview(m,o,plans[k],4) for k in candidates}
 select=lambda keys:min(keys,key=lambda k:pred[k]['risk'])
 methods=dict(B12=old[12],B48=old[48],B192=old[192],B384=old[384],archive=select(archive),screen=select(short),both=select(candidates))
 methods['guard']=methods['screen'] if pred[old[192]]['earlyfail'] else old[192]
 methods['guard384']=methods['both'] if pred[old[192]]['earlyfail'] else old[192]
 rows=[]
 for k in candidates:
  a=execute(m,o,plans[k],4)
  assert (a['stop']<820)==bool(pred[k]['earlyfail'])
  rows.append(dict(name=name,r=r,h=o['shape'],i=o['i'],cid=k,short=int(k in short),score=scores[k],**methods,**pred[k],**a))
 return rows
if __name__=='__main__':
 out.mkdir(exist_ok=True)
 t=time.time()
 with Pool(int(__import__('os').getenv('MORPHLAB_WORKERS','4'))) as pool:
  for r in ([44] if "confirm" in sys.argv else [41,42,43]):
   objects=pool.starmap(bank,[(r,i,h) for i in range(25) for h in shapes])
   (out/f'objects{r}.json').write_text(json.dumps(objects))
   for i in range(0,100,20):
    dest=out/f'run{r}_{i}.csv'
    if dest.exists():continue
    rows=sum(pool.map(task,[(name,r,o) for o in objects[i:i+20] for name in hands],chunksize=1),[])
    with open(dest.with_suffix('.tmp'),'w') as fp:
     w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    dest.with_suffix('.tmp').replace(dest);print(r,i,len(rows),round(time.time()-t,1),flush=True)

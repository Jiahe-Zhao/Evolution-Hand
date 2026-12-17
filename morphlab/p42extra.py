from morphlab.p42eval import *
def paths(m,o,rng):
 z=schema(m);u=m.nu;z['thumb']=[j for j in z['thumb'] if j<u];d=mj.MjData(m);obj=m.ngeom-1;d.qpos[u:]=o['pos'];start=np.zeros(u);start[-5:]=[-.55,.05,0,0,0]
 groups=[ [i]+b for i,b in zip(z['spread'],z['bend'])]+[z['thumb']]
 gs=[[m.geom(f'd{i}_{j}').id for j in range(len(b))] for i,b in enumerate(z['bend'])]+[[obj-3,obj-2,obj-1]]
 ids=np.full(m.ngeom,-1)
 for i,g in enumerate(gs):ids[g]=i
 d.qpos[:u]=start;mj.mj_forward(m,d)
 assert not any(c.dist<0 for c in d.contact)
 mg=o['mass']*.00981;best=-1e6;feas=0
 for k in range(192):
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
  yield start,ids,base,item,feas
def more(item):
 name,r,o=item;m=model(name,o);rng=np.random.default_rng([423,r,o['i'],shapes.index(o['shape'])])
 attempts=0;solved=None
 for p in paths(m,o,rng):
  k=p[3][2]
  if p[3][3]!=2:continue
  if attempts>=(4 if k<12 else 10 if k<48 else 20):continue
  attempts+=1
  alt=refine(m,o,p)
  if alt:
   solved=alt;break
 outrow=dict(name=name,rep=r,h=o['shape'],i=o['i'],attempts=attempts,k=-1,change=0,residual=0)
 for c in [2,3,4]:
  rec={j:-1 for j in ['stable','all9','depth','slip','updates']}
  if solved:
   pp,ch,e=solved;outrow.update(k=k,change=ch,residual=e)
   a=execute(m,o,pp,c);rec={j:a[j] for j in rec}
  outrow.update({j+str(c):v for j,v in rec.items()})
 return outrow
if __name__=='__main__':
 with Pool(6) as pool:
  for r in [1,2,3]:
   O=json.load(open(f'results/p42/b50_{r}.json'))
   with open(out/f'two{r}.csv','w') as f:
    for i,row in enumerate(pool.imap(more,[(f'H2{s}',r,o) for o in O for s in range(1,5)])):
     if i==0:w=csv.DictWriter(f,fieldnames=row);w.writeheader()
     w.writerow(row)
     if i%100==99:f.flush();print(r,i+1,time.ctime(),flush=True)

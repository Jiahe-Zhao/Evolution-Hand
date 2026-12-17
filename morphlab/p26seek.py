from morphlab.p26under import *
def seek():
 rng=np.random.default_rng(341)
 q0=base[0][20:];lo,hi=m.jnt_range[20:25].T
 qs=[q0]
 for q in np.clip(q0+rng.normal(size=(8000,5))*[.13,.14,.32,.23,.21],lo,hi):
  d.qpos[:30]=0;d.qpos[-7:]=o['pos'];d.qpos[20:25]=q;mj.mj_fwdPosition(m,d)
  if any(c.dist<0 for c in d.contact):continue
  v=np.zeros(6);gap=mj.mj_geomDistance(m,d,21,26,.25,v)
  if gap<.006 and v[5]-o['pos'][2]<-.014:qs.append(q)
 print(len(qs))
 args=[]
 for j in range(1600):
  q=qs[rng.integers(len(qs))] if j%5 else q0
  upper=orig[0][25:].copy() if j%3 else np.zeros(5)
  if j%3==1:upper=np.clip(upper+rng.normal(size=5)*.10,*m.jnt_range[25:30].T)
  args.append([q.tolist(),upper.tolist(),rng.uniform(.6,1.4),rng.uniform(0,.4),[int(rng.choice([0,30,60,120])),rng.choice([1.,1.5,2.,2.5]),rng.uniform(.6,1.9),rng.uniform(.1,.5),rng.uniform(.7,1.8),int(rng.choice([200,350,450]))]])
 return args
def run(args,tag):
 with Pool(22) as pool:
  a=[]
  for x,r in zip(args,pool.imap(test,args,chunksize=3)):
   if r and r[0]:a.append([r,x])
   if len(a)%10==1 and r and r[0]:print(len(a),np.round(r[:-1],2))
 a.sort(key=lambda p:p[0][1]);print('passing',len(a));(out/(tag+'.json')).write_text(json.dumps(a))
if __name__=='__main__':run(seek(),'seek')

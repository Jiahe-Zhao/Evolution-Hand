from morphlab.rest6 import *
name='x5z44s-0.5h0.2t0.6'
with open(out/'validation.csv','w') as f:
 w=csv.writer(f);w.writerow('version duration_ms spread deeper extra_ms original_ms peak_mm achieved_pct thenar_ms'.split())
 for n in ['previous',name]:
  m=mj.MjModel.from_binary_path(str('results/t6palm/z44a0.mjb' if n=='previous' else out/f'{n}.mjb'))
  for dur,sp,dp in [(550,0,0),(350,0,0),(750,0,0),(550,.05,0),(550,-.05,0),(550,0,.1)]:
   d=mj.MjData(m);q=np.zeros(30);ticks=np.zeros(3);peak=0
   for a in range(0,20,5):q[a+2:a+5]=[1.1+dp,1.35+dp,.65*(1.35+dp)]
   q[16]=sp
   for s in range(dur+250):
    d.ctrl[:]=q*min(1,s/dur);mj.mj_step(m,d)
    hits=set()
    for c in d.contact:
     if c.dist>=0:continue
     peak=max(peak,-c.dist*1000)
     for g in c.geom:
      k=m.geom(g).name
      if k.startswith('ulnar'):hits.add(0)
      if k.startswith('link_1_'):hits.add(1)
      if k=='ulnar_thenar':hits.add(2)
    for j in hits:ticks[j]+=1
   row=[n,dur,sp,dp,*ticks[:2],round(peak,3),round(100*d.qpos[:20].reshape(4,5)[:,2:].sum()/q[:20].reshape(4,5)[:,2:].sum(),2),ticks[2]]
   w.writerow(row);print(*row)

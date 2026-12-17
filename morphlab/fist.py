from morphlab.p2ik import *
for z in [0,24.34,48,55,60,65]:
 for sweep in [0,-.5,.85]:
  m=mj.MjModel.from_binary_path('results/p1topo/T%d.mjb'%(6 if z else 5));d=mj.MjData(m)
  if z>25:m.body('ulnar_thumb_cmc_base').pos[1:]=[.004,z*.001];mj.mj_setConst(m,d)
  q=np.zeros(m.nu);sel=[]
  for j,b in enumerate(m.actuator_trnid[:,0]):
   name=m.joint(b).name
   if name=='ulnar_thumb_sweep':q[j]=sweep
   if 'flex_' in name and 'digit_1' not in name:q[j]=[0,1.1,1.35,.8775][int(name[-1])];sel.append(j)
  peak=cnt=0;pairs=set()
  for s in range(800):
   d.ctrl[:]=q*min(s/550,1);mj.mj_step(m,d);hit=False
   for c in d.contact:
    names=tuple(m.body(m.geom_bodyid[g]).name for g in c.geom)
    if c.dist<0 and any('ulnar' in x for x in names):
     peak=max(peak,-1000*c.dist);hit=True;pairs.add(names)
   cnt+=hit
  print(z,sweep,round(100*d.qpos[m.actuator_trnid[sel,0]].sum()/q[sel].sum(),2),cnt,round(peak,3),pairs)

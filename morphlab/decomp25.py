from morphlab.static25b import *
base=Path('results/palm25')
with open(base/'vertical.csv','w') as f:
 w=csv.writer(f);w.writerow('id mode target_normal_z target_friction_z normal_z friction_z up fn_min palm_gap_mm'.split())
 for path in sorted(out.glob('L*.json')):
  for a in json.load(open(path)):
   t=a['data']
   if not t:continue
   n=a['name'];ID=f"{n}_{a['dx']}_{a['dz']}_{a['trial']}"
   m,d=model(n,'sphere',70 if n=='LH0020' else 50);d.qpos[:25]=t['q'];d.qpos[25:28]=t['center'];mj.mj_forward(m,d)
   nz=0;gaps=[]
   for i,r in zip(t['active'],t['normal_N']):
    if i in (0,4,8,12):
     c=next(c for c in d.contact if set(c.geom)=={i,19});nz+=r*c.frame[2]*(1 if c.geom[0]==i else -1);gaps.append(c.dist*1000)
   for mode in ['ramp','vecfast']:
    fn=mode+'_'+ID+'.npz';b=np.load(base/fn)['a'];assert np.array_equal(b[:,:30],np.load(Path('results/feedback25')/fn)['a'])
    if b[-1,0]<2000:continue
    u=b[-100:];w.writerow([ID,mode,nz,t['palm_N']-nz,*u[:,30:32].mean(0),u[:,13].mean(),min(u[:,12]),min(gaps)])

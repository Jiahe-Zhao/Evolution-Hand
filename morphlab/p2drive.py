from morphlab.native import *
def drive(args):
 name,k,i=args
 m=mj.MjModel.from_binary_path('results/gen8/H00/scene.mjb' if name=='H00' else f'results/stress128/{name}/scene.mjb')
 m.opt.timestep=.001;m.opt.gravity[:]=[0,0,-9.81]
 m.geom_gap[:6]=.0008;m.geom_gap[25:]=.0008
 d=mj.MjData(m);mj.mj_forward(m,d);lift=d.xaxis[:3,2].copy()*.14;d.qpos[:3]=lift
 F=[];peak=0;w=np.empty(6);other=False
 for step in range(650):
  t=min(1,step/450);d.ctrl[:]=qs[k]*(3-2*t)*t*t;d.ctrl[:3]=lift
  mj.mj_step(m,d);force=0
  for j,c in enumerate(d.contact):
   if c.dist>0:continue
   if min(c.geom)<6 or max(c.geom)>=25:
    if any(6<=g<25 for g in c.geom):other=True
    continue
   peak=max(peak,-1000*c.dist)
   if set(c.geom)=={24,9+4*i}:
    mj.mj_contactForce(m,d,j,w);force+=w[0]
  F.append(force)
 return [name,k,i,peak,min(F[-100:]),np.mean(F[-100:]),other,int(min(F[-100:])>.01 and peak<=.8 and not other)]
if __name__=='__main__':
 tasks=[(name,*r) for name in [r['name'] for r in csv.DictReader(open(out/'paths.csv'))] for r in json.loads((out/f'{name}.json').read_text())]
 with Pool(10) as pool,open(out/'drive.csv','w') as f:
  w=csv.writer(f);w.writerow('name sample finger maxPen minN meanN external passed'.split());w.writerows(pool.map(drive,tasks))

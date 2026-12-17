from morphlab.variable import *
from multiprocessing import Pool
import csv
out=Path('results/p2');out.mkdir(exist_ok=True)
qs=np.load('results/morphlab/audit.npz')['q']
def test(name):
 n=int(name[1]) if name.startswith('T') else 5
 if name.startswith('T'):m=mj.MjModel.from_binary_path(str(root/f'{name}.mjb'))
 else:
  folder=out/name;src='results/gen8/H00/scene.mjb' if name=='H00' else f'results/stress128/{name}/scene.mjb'
  m,_=generate(5,src,folder)
 d=mj.MjData(m);pal=m.body('palm').id
 joints=[m.joint(i).name for i in range(m.njnt)]
 base=mj.MjModel.from_binary_path('results/gen8/H00/scene.mjb')
 cols=[base.joint(i).name.split('Joints_')[-1] for i in range(32)]
 Q=qs[:,[cols.index(j.removeprefix('ulnar_')) for j in joints]]
 contacts=[];hits=[];valid=0;cross=np.zeros(len(Q))
 pairs=[(m.geom(prefix+'link_1_2').id,m.geom(f'link_{i}_3').id) for prefix in (['','ulnar_'] if n==6 else ['']) for i in range(2,5 if n==4 else 6)]
 p=np.empty(6)
 for k,q in enumerate(Q):
  d.qpos[:]=q;mj.mj_fwdPosition(m,d)
  cross[k]=max(0,-1000*d.contact.dist.min(initial=0))
  if cross[k]>.8:continue
  valid+=1
  for i,(g,h) in enumerate(pairs):
   gap=1000*mj.mj_geomDistance(m,d,g,h,.04,p)
   if gap>30:continue
   def pad(g,x):
    local=(x-d.geom_xpos[g])@d.xmat[m.geom_bodyid[g]].reshape(3,3)
    return local[1]>0 and local[2]>0
   if gap<=0 and any(set(c.geom)=={g,h} and c.dist<=0 for c in d.contact):contacts.append((k,i))
   if gap>=2 and pad(g,p[:3]) and pad(h,p[3:]):
    mid=1000*((p[:3]+p[3:])/2-d.xpos[pal])@d.xmat[pal].reshape(3,3)
    hits.append([k,i,gap,*mid])
 H=np.array(hits).reshape(-1,6);C=np.array(contacts).reshape(-1,2)
 np.savez_compressed(out/f'{name}.npz',hits=H,touch=C,depth=cross)
 return [name,valid,len(H),len(np.unique(np.floor(H[:,3:]/5),axis=0)),len(C)]+[int((H[:,1]==i).sum()) if i<len(pairs) else '' for i in range(8)]
if __name__=='__main__':
 names=['H00','T4','T5','T6']+[f"S{int(r['id']):03}" for r in csv.DictReader(open('results/stress128/results.csv')) if r['status']=='pass']
 with Pool(10) as pool,open(out/'p2.csv','w') as f:
  w=csv.writer(f);w.writerow('name valid candidates voxels touch index middle ring little u_index u_middle u_ring u_little'.split())
  for row in pool.imap(test,names):w.writerow(row);f.flush()

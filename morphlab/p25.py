from morphlab import indep as I,p2ik as K,own as O,refine as R
from pathlib import Path
from multiprocessing import Pool
import numpy as np, mujoco as mj, csv,inspect,itertools
out=Path('results/p25');out.mkdir(exist_ok=True)
bases=['H00','S034','S105']
grid={n+str(i)+str(j):(n,x,a) for n in bases for i,x in enumerate([-9,-3,0]) for j,a in enumerate([0,8,21])}
grid.update({n+'ref':(n,None,None) for n in bases})
def model(k,short):
 n,x,a=grid[k]
 path=f'wrap/{n}/T5' if short else ('gen8/' if n=='H00' else 'stress128/')+n+'/scene'
 m=mj.MjModel.from_binary_path('results/'+path+'.mjb')
 if x!=None:
  b=m.jnt_bodyid[20 if short else 26]
  m.body_pos[b]=origin+[x*.001,0,.000015*x*x]
  t=np.deg2rad(a/2);m.body_quat[b]=[np.cos(t),0,np.sin(t),0]
  mj.mj_setConst(m,mj.MjData(m))
 return m
origin=model('H00ref',True).body_pos[22].copy()
for mod,func,line in [(K,K.setup,' m=model(n,False)'),(I,I.simulate,' m=model(n,True);d=mj.MjData(m)')]:
 mod.model=model;s=inspect.getsource(func).splitlines();s[next(i for i,v in enumerate(s) if 'from_binary_path' in v)]=line;exec('\n'.join(s),vars(mod))
K.out=R.out=O.out=out;R.setup=O.setup=K.setup
s=inspect.getsource(O.run);exec(s[:s.index(' old=')]+' tasks=[]\n'+s[s.index(' tasks +='):],vars(O))
def opp(c):
 k,i=c;n=grid[k][0];p=out/f'{k}_{i}r.npy'
 np.save(p,np.load(f'results/rank90/{n}_{i}r.npy'))
 fixed=O.run(c)
 K.solve(c);R.plan(c)
 return fixed,O.run(c)
def ind(c):
 k,t=c;n=grid[k][0];search,r,e=I.case(c)
 f=I.simulate(k,t,ctrl[n,t],True)[0]
 return f,r,search,e
ctrl={(r['name'],r['task']):int(r['profile']) for tag in ['pilot','batch','rest','all','90'] if (I.out/f'{tag}_validation.csv').exists() for r in I.read(I.out/f'{tag}_validation.csv')}
if __name__=='__main__':
 for n in bases:
  for t in I.jobs:
   if (n,t) not in ctrl:ctrl[n,t]=I.case((n+'ref',t))[1]['profile']
 with Pool(20) as pool:
  a=pool.map_async(opp,itertools.product(grid,range(4)),chunksize=1)
  b=pool.map(ind,itertools.product(grid,I.jobs),chunksize=1)
  for i,key in enumerate(['fixed','adapt','search','events']):I.write(out/(key+'.csv'),[r for z in b for r in ([z[i]] if i<2 else z[i])])
  with open(out/'opp.csv','w') as f:
   w=csv.writer(f);w.writerow('control name finger mode trial peak ext distal pad mean passed'.split())
   for z in a.get():
    for tag,rows in zip(['fixed','adapt'],z):
     assert len(rows)==42
     for r in rows:w.writerow([tag,*r])

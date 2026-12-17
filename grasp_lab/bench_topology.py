"""Paired H21-H64 test. Run from grasp_lab after setup_lab.py."""
import os
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
from server import create,calibrate,attempts,dump,sample,Path,json
import hashlib,time
HANDS=[f'H{f}{s}' for f in range(2,7) for s in range(1,5)]
N=32
SEED=58623
OUT=Path('runs/topology')
def config(h,arm):
 return dict(json.load(open('active-v2/validation-config.json')),seed=SEED,samples=N,f=int(h[1]),s=int(h[2]),digits={},useExperience=False,experienceVersion=0,failureVersion=0,useCEM=True,criticVersion='v3',optimizeGrip=True,stageGrip=True,adaptiveGrip=arm=='F',independentGripRng=True)
def evaluate_one(h,i,arm):
 c=config(h,arm)
 m,o=create(c,h,i)
 assert m.nu==5+(int(h[1])-1)*(1+int(h[2]))
 q,initial,remaining=calibrate(m,o)
 o['pregrasp']=q.tolist()
 row=dict(hand=h,i=i,arm=arm,nu=m.nu,torque=float(m.actuator_forcerange[:,1].sum()),massG=1000*m.body_mass[:-1].sum(),obj=o,remaining=remaining,attempts=[])
 if not remaining:
  result=attempts(dict(c,_hand=h),m,o,i,False,lambda k:(None,lambda:None))
  row['attempts']=result['attempts']
 return row
def pair(h,i):
 rows=[evaluate_one(h,i,a) for a in 'EF']
 a,b=[r['attempts'] for r in rows]
 assert dump(a[:1])==dump(b[:1])
 path=OUT/f'{h}_{i:02}.json'
 tmp=path.with_suffix('.tmp');tmp.write_bytes(dump(rows));tmp.replace(path)
 return h,i,len(a),len(b)
if __name__=='__main__':
 import sys
 OUT.mkdir(parents=True,exist_ok=True)
 stones=[sample('rock',42000+SEED,i)['stone'] for i in range(N)]
 assert len(set(stones))==N
 for file in ['critic-report.json','critic-v2-report.json','critic-v3-report.json']:
  data=json.load(open(file))
  for k in ('train','val','test'):assert not set(stones).intersection(data[k]['stones'])
 assert not set(stones).intersection(json.load(open('reference/stones.json')))
 start=time.monotonic()
 with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','7'))) as pool:
  fs=[pool.submit(pair,h,i) for i in range(N) for h in HANDS if not (OUT/f'{h}_{i:02}.json').exists()]
  for n,f in enumerate(as_completed(fs)):
   try:print(n+1,round(time.monotonic()-start,1),*f.result(),flush=True)
   except Exception:
    import traceback;traceback.print_exc()

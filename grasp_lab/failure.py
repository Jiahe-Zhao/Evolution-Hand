import json,hashlib
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
import experience

# World directions sample the same rotated convex support used by MuJoCo.
u=np.arange(64)+.5
z=1-u/32
az=u*np.pi*(3-np.sqrt(5))
directions=np.c_[np.sqrt(1-z*z)*np.cos(az),np.sqrt(1-z*z)*np.sin(az),z]
@lru_cache(maxsize=8192)
def support(stone,quat):
 rng=np.random.default_rng(stone)
 verts=rng.normal(size=(62,3));verts/=np.linalg.norm(verts,axis=1)[:,None]
 verts*=rng.uniform(.8,1.12,(62,1))*[1,.9,1.22]
 world=Rotation.from_quat(np.roll(quat,-1)).apply(verts)
 return (directions@world.T).max(axis=1)

def signature(o):return support(o['stone'],tuple(o['pos'][3:]))
def distance(a,b):
 return float(np.sqrt(np.mean((signature(a)-signature(b))**2))) if a['shape']=='rock' else 0.

def save(hand,o,attempts):
 rows=[]
 for x in attempts:
  if x['all9'] or not x.get('target'):continue
  e={k:o[k] for k in ('digits','pos','mass','mu','D','stone','pregrasp','com')}
  e.update({k:x[k] for k in ('target','gain','mode','reason','stable','mask')})
  data=json.dumps(e,sort_keys=True,default=lambda a:a.tolist())
  key=hashlib.sha256((hand+o['shape']+data).encode()).hexdigest()
  rows.append((key,hand,o['shape'],data))
 if rows:
  with experience.connect() as con:con.executemany('insert or ignore into failures(fingerprint,hand,shape,entry) values(?,?,?,?)',rows)

def lookup(c,o):
 if not c.get('avoidFailures') or not c.get('failureVersion'):return []
 found=[]
 with experience.connect() as con:
  for ix,data in con.execute('select id,entry from failures where hand=? and shape=? and id<=?',(c['_hand'],o['shape'],c['failureVersion'])):
   e=json.loads(data)
   if e['stable'] and c['task']!='抗扰持握':continue
   d=np.linalg.norm(np.subtract(e['pos'][:3],o['pos'][:3]))/.025
   d+=sum(abs(np.log(e[k]/o[k])) for k in ('D','mass','mu'))
   if d>1.5:continue
   d+=np.mean([np.linalg.norm(np.subtract(e['digits'].get(k,[100,100,0,0,0]),o['digits'].get(k,[100,100,0,0,0]))/[15,12,5,5,5]) for k in ['thumb']+['d'+str(i) for i in range(int(c['_hand'][1])-1)]])
   if c.get('geometryMatch'):d+=4*distance(o,e)
   if d<2.1:found.append((d,ix,e))
 return sorted(found)[:60]

def penalty(q,mode,gain,known,history):
 # Strictly avoid identical failed commands; penalize neighboring actions only.
 cost=0.;match=None
 for d,ix,x in known+[(0,-a['attempt'],a) for a in history]:
  diff=np.subtract(q,x['target'])
  norm=np.sqrt(np.mean(diff**2))
  if norm>.16:continue
  same=(mode==x['mode'])
  delta=abs(gain-x['gain'])
  if same and delta<1e-6 and norm<1e-5 and d<1e-6:return 1e6,ix
  value=(1.5 if x["stable"] else 6)*np.exp(-2.5*d-65*norm**2-2*delta)*(1 if same else .65)
  if value>cost:cost=float(value);match=ix
 return cost,match

if __name__=='__main__':
 from pathlib import Path
 for f in sorted(Path('runs').glob('*.json')):
  j=json.loads(f.read_text())
  if j['config'].get('experienceTest'):continue
  for r in j['rows']:
   for a in r['rows']:
    if a.get('attempts'):save(r['hand'],a['obj'],a['attempts'])
 print(experience.stats())

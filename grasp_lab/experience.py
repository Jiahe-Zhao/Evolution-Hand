import json,sqlite3,hashlib
from pathlib import Path
import numpy as np
db='runs/grasps.sqlite'
def connect():
 con=sqlite3.connect(db,timeout=15)
 con.execute('CREATE TABLE IF NOT EXISTS grasps(id INTEGER PRIMARY KEY, fingerprint TEXT UNIQUE, hand TEXT, shape TEXT, entry TEXT)')
 con.execute('CREATE TABLE IF NOT EXISTS failures(id INTEGER PRIMARY KEY, fingerprint TEXT UNIQUE, hand TEXT, shape TEXT, entry TEXT)')
 return con

def stats():
 with connect() as con:
  n,end=con.execute('select count(*),max(id) from grasps').fetchone()
  count,last=con.execute('select count(*),max(id) from failures').fetchone()
  return dict(failures=count,failureVersion=last or 0,size=n,version=end or 0,strict=con.execute("select count(*) from grasps where json_extract(entry,'$.mask')='111111111'").fetchone()[0])

def learn(hand,obj,attempts):
 vals=[]
 for t in attempts:
  if not(t.get('stable') and t['depth']<=.8 and t.get('target') and t.get('contact',0)>=90 and t['slip']<=10 and t['drift']<=1):continue
  entry={k:obj[k] for k in ('digits','pos','mass','mu','D','stone','pregrasp')}
  entry.update({k:t[k] for k in ('mask','gain','mode','target','slip')})
  data=json.dumps(entry,sort_keys=True,default=lambda x:x.tolist())
  vals.append((hashlib.sha256((hand+obj['shape']+data).encode()).hexdigest(),hand,obj['shape'],data))
 if vals:
  with connect() as con:con.executemany("insert or ignore into grasps(fingerprint,hand,shape,entry) values(?,?,?,?)",vals)

def nearest(hand,o,version,geometry=False):
 if not version:return []
 keys=['thumb']+['d'+str(i) for i in range(int(hand[1])-1)]
 def morphology(x):return np.array([x['digits'].get(k,[100,100,0,0,0]) for k in keys])
 orig=morphology(o);out=[]
 with connect() as con:
  for ix,data in con.execute('select id,entry from grasps where hand=? and shape=? and id<=? order by id',(hand,o['shape'],version)):
   e=json.loads(data)
   d=np.sqrt(np.mean(((morphology(e)-orig)/[10,8,3,3,3])**2))
   d+=np.linalg.norm(np.subtract(o['pos'][:3],e['pos'][:3]))/.025
   d+=.4*(1-abs(np.dot(o['pos'][3:],e['pos'][3:])))
   d+=sum(abs(np.log(o[k]/e[k])) for k in ('mass','mu','D'))
   if d>2.5:continue
   if geometry:
    from failure import distance
    d+=1.2*distance(o,e)
   priority=d+.08*e['mask'].count('0')+.02*e['slip']
   out.append((priority,ix,e))
 return sorted(out)[:12]

def templates(matches,start,limit):
 result=[]
 for k in range(max(1,limit*3//4)):
  _,ix,e=matches[k%len(matches)]
  delta=np.subtract(e['target'],e['pregrasp'])
  result.append((start+delta*[1.35,1.65,1.15][(k//len(matches))%3],ix,e))
 return result

if __name__=='__main__':
 for f in sorted(Path('runs').glob('*.json')):
  j=json.loads(f.read_text())
  if j.get('config',{}).get('experienceTest'):continue
  for r in j.get('rows',[]):
   for s in r['rows']:
    if s.get('attempts'):learn(r['hand'],s['obj'],s['attempts'])
 print(stats())

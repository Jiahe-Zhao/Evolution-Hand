from physics import *
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from itertools import islice
import json,random,uuid,threading,traceback,csv
root=Path('runs');root.mkdir(exist_ok=True)
jobs={}
mutex=threading.Lock()
def dump(x):return json.dumps(x,default=lambda v:v.tolist(),ensure_ascii=False).encode()
def create(c,h,i,verify=False):
 o=bank(9000*verify+c['seed'],i,c['test'] if verify else c['shape'],mass=c['mass'],D=c['size'],mu=c['mu'])
 if c.get('pose') and (not verify or c.get('pinTest')):
  a=np.asarray(c['pose'],float)
  assert a.shape==(6,) and np.isfinite(a).all() and max(abs(a))<=360
  o['pos']=[*(a[:3]/1000),*np.roll(R.from_euler('xyz',a[3:],degrees=True).as_quat(),1)]
  o['quat']=o['pos'][3:]
  for key in ('x','z','height','tilt','yaw'):o.pop(key,None)
 o['digits']=c.get('digits',{})
 m=model(h,o)
 if c['torque']:
  m.actuator_forcerange[:]*=c['torque']/sum(m.actuator_forcerange[:,1])
 return m,o
def geometry(c):
 m,o=create(c,'H%d%d'%(c['f'],c['s']),c.get('sample',0),c.get('verify',False))
 d=mj.MjData(m);d.qpos[m.nu-5:m.nu]=[-.55,.05,0,0,0];d.qpos[-7:]=o['pos'];mj.mj_forward(m,d)
 joints=[]
 for k in range(m.nu):
  name=m.joint(k).name
  low,high=m.jnt_range[k]
  d.qpos[k]=np.clip(np.radians(c.get('preview',{}).get(name,np.degrees(d.qpos[k]))),low,high)
  joints.append([name,*np.degrees([low,high,d.qpos[k]])])
 mj.mj_forward(m,d)
 pose=[*(d.qpos[-7:-4]*1000),*R.from_quat(np.roll(d.qpos[-4:],-1)).as_euler('xyz',degrees=True)]
 result=[]
 for i,t in enumerate(m.geom_type):
  g=dict(type=int(t),pos=d.geom_xpos[i]*1000,R=d.geom_xmat[i],size=m.geom_size[i]*1000)
  if t==7:
   k=m.geom_dataid[i];a=m.mesh_vertadr[k];b=m.mesh_faceadr[k];g.update(vertices=m.mesh_vert[a:a+m.mesh_vertnum[k]]*1000,faces=m.mesh_face[b:b+m.mesh_facenum[k]])
  result.append(g)
 return dict(pose=pose,joints=joints,gap=gap(m,d),parts=result,dof=m.nu,torque=sum(m.actuator_forcerange[:,1]))
def gap(m,d):
 return min(mj.mj_geomDistance(m,d,k,m.ngeom-1,1,None) for k in range(m.ngeom-1))*1000
traces=root/'traces';traces.mkdir(exist_ok=True)
def frame(i,d,force):
 return [i,force,np.hstack((1000*d.geom_xpos,d.geom_xmat)).round(7).tolist()]
import experience,failure
from retry import calibrate,attempts
def evaluate(c,h,i,v,live=None):
 m,o=create(c,h,i,v)
 start,initial,remaining=calibrate(m,o)
 o['pregrasp']=start.tolist()
 if remaining:
  return dict(invalid=True,initial=initial,remaining=remaining,stable=0,all9=0,depth=max(x[2] for x in remaining),slip=0,drift=0,obj=o,dof=m.nu,attempts=[])
 def factory(k):
  frames=[]
  if live:live(dict(begin=k+1))
  def record(t,state,force):
   item=frame(t,state,force);frames.append(item)
   if live:live(item)
  def save():
   if live:return None
   import gzip
   key=uuid.uuid4().hex
   (traces/(key+'.gz')).write_bytes(gzip.compress(dump(frames),compresslevel=1))
   return key
  return record,save
 r=attempts(dict(c,_hand=h),m,o,i,v,factory)
 if c.get('saveFailure',True):failure.save(h,o,r['attempts'])
 if c.get('saveSuccess',True):experience.learn(h,o,r['attempts'])
 return dict(**r,initial=initial,obj=o,dof=m.nu,handMassG=1000*sum(m.body_mass[:-1]),tipLengthMM=float(m.geom_size[m.geom('d0_0').id,1]*2000),radiusMM=float(m.geom_size[m.geom('d0_0').id,0]*1000))
def mutate(c,h,base,rng):
 d=copy.deepcopy(base)
 if not c.get('jointSearch') or 'digits' in c['locks']:return d
 for key in ['thumb']+['d'+str(k) for k in range(int(h[1])-1)]:
  vals=d.setdefault(key,[100,100,0,0,0])
  for k,sigma in enumerate([6,4,1.5,1,1]):
   if f'{key}.{k}' in c['locks'] or rng.random()>c['mutation']:continue
   low,high=(70,130) if k<2 else (-10,10)
   vals[k]=round(min(high,max(low,vals[k]+rng.gauss(0,sigma))),1)
  if key!='thumb' and f'{key}.2' not in c['locks']:
   vals[2]=max(vals[2],round(np.ceil((5.6*vals[1]/100-5.6)*10)/10,1))
 return d
def viable(c,h,base,rng):
 for _ in range(12):
  genes=mutate(c,h,base,rng)
  if genes==base:return genes
  m,o=create(dict(c,digits=genes),h,0)
  _,_,rem=calibrate(m,o)
  if not any('obj' not in x[:2] for x in rem):return genes
 return base
def run(j):
 with mutex:
  c=j['config'];rng=random.Random(c['seed'])
  try:
   pool=['H%d%d'%(a,b) for a in range(c['lo'],c['hi']+1) for b in range(1,c['maxs']+1) if ('f' not in c['locks'] or a==c['f']) and ('s' not in c['locks'] or b==c['s'])]
   rng.shuffle(pool);start='H%d%d'%(c['f'],c['s']);pool.remove(start);pool.insert(0,start)
   base=c.get('digits',{});genetic=random.Random(c['seed']+111);baseline=random.Random(c['seed']+222)
   joint=c.get('jointSearch') and 'digits' not in c['locks']
   N=min(100 if joint else len(pool),c['pop']*c['gens']);j.update(total=2*N+min(N,3),status='计算中')
   def test(h,stage,g,parent='',digits=None,source=None):
    while j['status']=='暂停':threading.Event().wait(.2)
    if j['status']=='停止':raise InterruptedError
    count=c['repeat'] if stage=='复验' else c['samples']
    rows=[]
    for i in range(count):
     try:rows.append(evaluate(dict(c,digits=digits),h,i,stage=='复验'))
     except Exception as e:rows.append(dict(error=type(e).__name__+str(e)))
    if any('error' in x for x in rows):raise RuntimeError(h+' '+next(x['error'] for x in rows if 'error' in x))
    ok=sum(x.get('all9' if c['task']=='抗扰持握' else 'stable',0) for x in rows)
    stable=sum(x.get('stable',0) for x in rows);dof=next((x['dof'] for x in rows if 'dof' in x),100)
    r=dict(uid=len(j["rows"]),source=source,digits=digits,hand=h,stage=stage,g=g,parent=parent,rows=rows,passN=ok,n=count,stable=stable,dof=dof,invalid=sum(bool(x.get('invalid')) for x in rows),score=round(-5*sum(bool(x.get('invalid')) for x in rows)/count+(ok+.15*stable)/count-c['cost']*dof/30,4))
    if c.get('slipObjective',True):
     progress=sum(max(0,x.get('stop',0)-700)/500 for x in rows)/count
     quality=sum(max(0,1-x['slip']/10) for x in rows if not x.get('invalid'))/count
     anti=sum(x.get('mask','').count('1') for x in rows)/(9*count)
     cost=c['cost']*dof/30 if stable==count else 0
     r['score']=round(3*ok/count+1.5*stable/count+.4*progress+.25*quality+.2*anti-5*r['invalid']/count-min(.1,cost),6)
    j['rows'].append(r);return r
   random_baseline=random.Random(c["seed"]+333);archive=[];choices=pool.copy()
   for i in range(N):
    if not pool:pool=choices.copy();rng.shuffle(pool)
    elite=max(archive,key=lambda r:r['score']) if i>=c['pop'] else None
    if elite and not c.get('paired') and rng.random()<c['mutation']:
     pool.sort(key=lambda h:sum(abs(int(a)-int(b)) for a,b in zip(elite['hand'][1:],h[1:])))
    h=pool.pop(0)
    digits=viable(c,h,elite['digits'] if elite else base,genetic) if i else base
    archive.append(test(h,'搜索',1+i//c['pop'],elite['hand'] if elite else '',digits,elite['uid'] if elite else None))
   for i in range(N):
    if i%len(choices)==0:baseline.shuffle(choices)
    h=choices[i%len(choices)]
    test(h,'随机',0,digits=viable(c,h,base,random_baseline) if joint else base)
   for r in sorted(archive,key=lambda x:-x['score'])[:3]:test(r['hand'],'复验',0,digits=r['digits'],source=r['uid'])
   j['status']='完成'
  except InterruptedError:pass
  except Exception as e:traceback.print_exc();j.update(status='错误',error=str(e))
  (root/(j['id']+'.json')).write_bytes(dump(j))
class API(BaseHTTPRequestHandler):
 def send(self,data,mime='application/json'):
  self.send_response(200);self.send_header('Content-Type',mime);self.end_headers();self.wfile.write(data)
 def do_GET(self):
  p=self.path[1:]
  if p.startswith('asset/'):
   _,k,h=p.split('/')
   h,_,uid=h.partition('-')
   if not k.isalnum() or not (root/(k+'.json')).exists():return self.send_error(404)
   j=json.loads((root/(k+'.json')).read_text())
   if not any(r['hand']==h for r in j['rows']):return self.send_error(404)
   row=next(r for r in j['rows'] if r['hand']==h and (not uid or r.get('uid')==int(uid)))
   x=hand_xml(h,row.get('digits',j['config'].get('digits',{})));cap=j['config']['torque']
   if cap:
    a=x.find('actuator');ratio=cap/sum(float(y.get('forcerange').split()[1]) for y in a)
    for y in a:y.set('forcerange',fmt([float(z)*ratio for z in y.get('forcerange').split()]))
   return self.send(ET.tostring(x),'application/xml')
  if p.startswith('trace/'):
   import gzip
   key=p[6:]
   if not key.isalnum() or not (traces/(key+'.gz')).exists():return self.send_error(404)
   return self.send(gzip.decompress((traces/(key+'.gz')).read_bytes()))
  if p.startswith('job/'):
   k=p[4:]
   if not k.isalnum() or (k not in jobs and not (root/(k+'.json')).exists()):return self.send_error(400)
   return self.send(dump(jobs[k]) if k in jobs else (root/(k+'.json')).read_bytes())
  if p=='critic-v3':return self.send(Path('critic-v3-report.json').read_bytes())
  if p=='critic-v2':return self.send(Path('critic-v2-report.json').read_bytes())
  if p=='critic':return self.send(Path('critic-report.json').read_bytes())
  if p=='experience':return self.send(dump(experience.stats()))
  if p=='history.js':return self.send(Path('history.js').read_bytes() if Path('history.js').exists() else b'window.labExamples=[]','text/javascript')
  if p=='history':
   return self.send(dump([r for r in csv.DictReader(open('results/p42d/summary.csv')) if r['group']=='all']))
  if p.startswith('H') and p in [x.name for x in Path('results/p41').glob('H*.xml')]:return self.send(Path('results/p41',p).read_bytes(),'application/xml')
  if p in ['three.module.js','three.core.js']:return self.send(Path('node_modules/three/build',p).read_bytes(),'text/javascript')
  if p in ('','app.js','style.css'):return self.send(Path(p or 'index.html').read_bytes(),{'':'text/html; charset=utf-8','app.js':'text/javascript','style.css':'text/css'}[p])
  self.send_error(404)
 def do_POST(self):
  if self.headers.get('Origin','http://'+self.headers['Host'])!='http://'+self.headers['Host'] or self.headers['Host'] not in ['localhost:8765','127.0.0.1:8765']:return self.send_error(403)
  try:
   c=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
   if self.path=='/control':
    j=jobs[c['id']];assert j['status'] in ('计算中','暂停') and c['op'] in ('计算中','暂停','停止');j['status']=c['op'];return self.send(b'{}')
   assert 2<=c['lo']<=c['f']<=c['hi']<=6 and 1<=c['s']<=c['maxs']<=4 and c['shape'] in shapes and c['test'] in shapes
   assert 1<=c['short']<=c['paths']<=384 and 1<=c['pop']<=20 and 1<=c['gens']<=20 and 1<=min(c['repeat'],c['samples'])<=max(c['repeat'],c['samples'])<=100 and c['control'] in [2,3,4]
   assert 20<=c['size']<=80 and 5<=c['mass']<=500 and .1<=c['mu']<=2 and 0<=c['torque']<=100 and 0<=c['seed']<100000
   assert 1<=int(c.get('tries',4))<=32
   if self.path!='/live':c.pop('offset',None)
   if self.path=='/geometry':return self.send(dump(geometry(c)))
   c['failureVersion']=experience.stats()['failureVersion'] if c.get('avoidFailures') else 0
   c['experienceVersion']=experience.stats()['version'] if c.get('useExperience') else 0
   if self.path=='/live':
    self.send_response(200);self.send_header('Content-Type','application/x-ndjson');self.end_headers()
    def stream(data):
     self.wfile.write(dump(data)+b'\n');self.wfile.flush()
    try:stream(evaluate(c,'H%d%d'%(c['f'],c['s']),0,False,stream))
    except (BrokenPipeError,ConnectionResetError):pass
    except Exception as e:stream(dict(error=str(e)))
    return
   assert self.path=='/run'
   k=uuid.uuid4().hex;j=jobs[k]=dict(id=k,config=c,status='排队',rows=[])
   threading.Thread(target=run,args=(j,),daemon=True).start();self.send(dump(dict(id=k)))
  except Exception as e:self.send_error(400)
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8765),API).serve_forever()

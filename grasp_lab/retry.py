import cem,recovery
import numpy as np,mujoco as mj
import experience,failure,critic
from physics import paths,preview,execute
from itertools import islice

def contacts(m,d):
 return [(m.geom(int(a.geom1)).name,m.geom(int(a.geom2)).name,round(-1000*a.dist,5)) for a in d.contact if a.dist<0]

def calibrate(m,o):
 d=mj.MjData(m);d.qpos[-7:]=o['pos'];d.qpos[m.nu-5:m.nu]=[-.55,.05,0,0,0]
 mj.mj_forward(m,d);before=contacts(m,d)
 for _ in range(30):
  if not any(a.dist<0 for a in d.contact):break
  J=[];delta=[]
  for a in d.contact:
   if a.dist>=0:continue
   jac=np.zeros((3,m.nv))
   A=jac.copy()
   for g,t in zip(a.geom,[A,jac]):mj.mj_jac(m,d,t,None,a.pos,m.geom_bodyid[g])
   J.append(a.frame[:3]@(jac-A)[:,:m.nu]);delta.append(.00025-a.dist)
  J=np.array(J)
  step=J.T@np.linalg.solve(J@J.T+np.eye(len(J))*1e-6,delta)
  if np.linalg.norm(step)<1e-7:break
  d.qpos[:m.nu]=np.clip(d.qpos[:m.nu]+np.clip(step,-.12,.12),*m.jnt_range[:m.nu].T)
  mj.mj_forward(m,d)
 return d.qpos[:m.nu].copy(),before,contacts(m,d)

def reason(r):
 if r['depth']>.8:return '穿透超限'
 if r['slip']>10:return '滑移超限'
 if r['drift']>1:return '持续漂移'
 if not r['stable']:return '接触不足'
 return '抗扰通过' if r['all9'] else '抓稳，抗扰未过'

def rank(r):
 return (r['all9'],r['stable'],r['mask'].count('1'),r['depth']<=.8,r['stop'],-r['drift'],-r['slip'],-r['depth'])

def attempts(c,m,o,i,v,record_factory):
 limit=int(c.get('tries',4));assert 1<=limit<=32
 offset=int(c.get('offset',0));history=[];used=set();gain=1.;mode=c['control']
 matches=experience.nearest(c['_hand'],o,c.get('experienceVersion',0),c.get('geometryMatch')) if c.get('useExperience') else []
 known=failure.lookup(c,o)
 for k in range(offset,offset+limit):
  refs=[];source=None
  if k==0 and matches:
   refs=experience.templates(matches,np.array(o['pregrasp']),c['paths'])
   if c.get('guardExperience',True) and c['paths']>=2 and c['short']>=2:
    refs=refs[:c['paths']//2]
    o['_ends']=[None]*(c['paths']-len(refs))+[x[0] for x in refs]
   else:o['_ends']=[x[0] for x in refs]
  if history:
   best=max(history,key=rank)
   if best['depth']>.8 or history[-1]['depth']>.8:
    mode=4;gain=max(.65,history[-1]['gain']*.7);action='减压制动'
   elif best['stable']:
    mode=4;gain=[1.1,.9,1.2][k%3];action='重选对向支撑'
   else:
    mode=3 if k%3==1 else 4;gain=[1.1,1.45,1.9,1.25,1.65][(k-1)%5];action='触觉补紧' if mode==3 else '换位包覆'
  elif k:mode=4;gain=1.25;action='重新规划'
  else:action='原方案'
  o['grip']=gain
  rng=np.random.default_rng([c['seed'],i,int(v)]+([k] if k else []))
  version=c.get('criticVersion','v1')
  kind=None;failed=[];cfg=c
  if history and c.get('adaptiveGrip') and c.get('stageGrip') and c.get('useCEM') and c.get('optimizeGrip',True) and c.get('useCritic') and version=='v3' and o['shape']=='rock' and c['paths']>=6:
   kind,failed=recovery.decide(history)
   action={'tighten':'原位补紧','ease':'原位减压','repose':'重新选姿'}[kind]
   mode=history[-1]['mode']
   if kind=='repose':
    mode=4;gain=1.1 if history[-1]['depth']<.64 else .9
    cfg=dict(c,stageGrip=False,focusFailures=failed)
  if kind in ('tighten','ease'):
   result=recovery.pressure(c,m,o,p,kind,failed,known,history)
  else:
   result=cem.generate(cfg,m,o,rng,refs,mode,gain,known,history,used)
  plans,refs,penalties,predictions,bonus,rounds,changed,gains=result
  generated=c['paths']
  top=sorted(plans,key=lambda p:-p[0])[:c['short']]
  staged=bool(rounds and rounds[-1].get('stage')=='grip')
  if refs and not staged:
   mixed=c.get('guardExperience',True) and c['paths']>=2 and c['short']>=2
   reuse=sorted([q for q in plans if q[1][3][2] in refs and q[1][3][3]>=2],key=lambda p:-p[0])
   regular=sorted([q for q in plans if q[1][3][2] not in refs],key=lambda p:-p[0])
   n=min(len(reuse),(c['short']+1)//2 if mixed else c['short'])
   top=(reuse[:n]+regular[:c['short']-n]) or top
  def risk(x):
   if not refs or x[1][3][2] not in refs:return preview(m,dict(o,grip=float(gains[x[1][3][2]])),x[1],mode)['risk']
   e=refs[x[1][3][2]][2]
   return preview(m,dict(o,grip=e['gain']),x[1],e['mode'])['risk']
  risks={x[1][3][2]:risk(x) for x in top}
  if staged or kind:rounds[-1]['previewIds']=list(risks)
  selected=min(top,key=lambda x:risks[x[1][3][2]]+penalties.get(x[1][3][2],(0,None))[0]-bonus.get(x[1][3][2],0))
  p=selected[1]
  gain=float(gains[p[3][2]]);o['grip']=gain
  cost,neighbor=penalties.get(p[3][2],(0,None))
  if cost>=1e6:
   # No fresh shortlisted plan: vary pressure instead of repeating the failed command.
   mode=4;action='避开失败压力';refs=[]
   gain=next(g for g in np.linspace(.85,1.65,121) if failure.penalty(p[3][0],mode,g,known,history)[0]<1e6)
   o['grip']=gain
  if refs and p[3][2] in refs:
   _,source,e=refs[p[3][2]]
   gain=e['gain'];mode=e['mode'];o['grip']=gain;action='经验复用 #'+str(source)
  used.add(p[3][0].round(5).tobytes())
  record,save=record_factory(k)
  r=execute(m,o,p,mode,record)
  if predictions and cost>=1e6:
   predictions[p[3][2]]=critic.details([critic.features(m,c['_hand'],o,p[3][0],mode,gain)],version)[0]
  r.update(cemRounds=rounds,cemSelected=bool(rounds and (rounds[-1]["source"] if staged else p[3][2])>=rounds[0]['count']),generated=generated,previews=len(top),criticVersion=version if predictions else None,critic=predictions.get(p[3][2]),criticCount=len(predictions),failureMatch=neighbor,failurePenalty=cost,reordered=changed,experienceId=source,attempt=k+1,action=action,gain=gain,mode=mode,reason=reason(r),trace=save(),target=p[3][0].tolist())
  if kind:r.update(recovery=kind,failedBranches=failed)
  history.append(r)
  if r['all9'] or (c['task']=='撤托持握' and r['stable']):break
 best=max(history,key=rank);o['grip']=best['gain']
 return dict(best,attempts=history)

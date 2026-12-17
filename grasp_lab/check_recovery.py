import json,csv,hashlib
from pathlib import Path
import numpy as np
H=Path('adaptive')
ids=[(H/f'{k}.id').read_text() for k in range(4)]
jobs=[json.load(open(Path('runs')/(i+'.json') if (Path('runs')/(i+'.json')).exists() else H/(i+'.tmp'))) for i in ids]
arms=[[r['rows'][0] for r in j['rows']] for j in jobs]
labels=['C · v2 联合','D · v3 联合','E · v3 分阶段','F · 自适应']
names=['first_hold','first_all9','tries','hold','all9']
def run():
 stones=json.load(open(H/'stones.json'))
 assert len(set(stones))==96
 for v in ('v2','v3'):
  d=json.load(open('critic-'+v+'-report.json'))
  assert d['sha256']==hashlib.sha256(Path('critic-'+v+'.npz').read_bytes()).hexdigest()
  for k in ('train','val','test'):assert not set(stones).intersection(d[k]['stones'])
 for k,j in enumerate(jobs):
  assert len(j['rows'])==96 and all(r['hand']=='H54' for r in j['rows'])
  assert j['config']==dict(jobs[0]['config'],criticVersion=['v2','v3','v3','v3'][k],optimizeGrip=True,stageGrip=k>=2,adaptiveGrip=k==3)
 for i,ss in enumerate(zip(*arms)):
  assert all(s['obj']['stone']==stones[i] and s.get('invalid')==ss[0].get('invalid') for s in ss)
  for key in ['pos','pregrasp','com','digits','mass','mu','D','shape']:assert all(s['obj'][key]==ss[0]['obj'][key] for s in ss)
 M=np.zeros((4,96,5))
 with open(H/'attempts.csv','w') as f,open(H/'paired.csv','w') as g:
  t=csv.writer(f);p=csv.writer(g)
  t.writerow('id stone arm try gain mode selected generated previews hold mask all9 peak_mm slip_mm trace recovery failed_branches'.split())
  p.writerow(['id','stone','arm','valid']+names)
  for k,arm in enumerate(arms):
   for i,s in enumerate(arm):
    a=s['attempts']
    assert len(a)==(0 if s.get('invalid') else s['attempt'] if s['all9'] else 5)
    for x in a:
     assert x['criticVersion']==jobs[k]['config']['criticVersion']
     assert (x['generated'],x['previews'],x['criticCount'])==(12,2,12)
     assert sum(r['count'] for r in x['cemRounds'])==12
     if k==3:
      if x['attempt']==1:
       base=arms[2][i]['attempts'][0]
       assert all(x[key]==base[key] for key in x if key!='trace')
      else:
       prev=a[x['attempt']-2]
       assert x['failedBranches']==([j for j,v in enumerate(prev['mask']) if v=='0'] if prev['stable'] else [])
       assert (x['target']==prev['target'])==(x['recovery']!='repose')
       if x['recovery']=='tighten':assert x['gain']>prev['gain']
       if x['recovery']=='ease':assert x['gain']<prev['gain']
       assert len(set(x['cemRounds'][-1]['previewIds']))==2
     assert bool(x['stable'])==(x['depth']<=.8 and x['slip']<=10 and x['drift']<=1 and x['contact']>=90 and x['stop']==1199)
     assert bool(x['all9'])==(x['stable'] and x['mask']=='111111111')
     assert Path('runs/traces/'+x['trace']+'.gz').exists()
     t.writerow([i+1,stones[i],'CDEF'[k],x['attempt'],x['gain'],x['mode'],x['chosen'],12,2,x['stable'],x['mask'],x['all9'],x['depth'],x['slip'],x['trace'],x.get('recovery',''),str(x.get('failedBranches',[]))])
    if a:M[k,i]=[a[0]['stable'],a[0]['all9'],len(a),s['stable'],s['all9']]
    p.writerow([i+1,stones[i],'CDEF'[k],int(bool(a)),*M[k,i].astype(int)])
 valid=M[0,:,2]>0
 print('n',valid.sum(),'invalid',np.where(~valid)[0]+1)
 print(M.sum(1))
 C={'F-C':[-1,0,0,1],'F-D':[0,-1,0,1],'F-E':[0,0,-1,1]}
 report={}
 for l,name in enumerate(names):
  y=M[:,:,l][:,valid] if l==2 else M[:,:,l]*100
  ix=np.random.default_rng(1729).integers(y.shape[1],size=(20000,y.shape[1]))
  q=report[name]={'mean':y.mean(1).tolist()}
  for key,w in C.items():
   d=w@y
   q[key]=[float(d.mean()),*np.quantile(d[ix].mean(1),[.025,.975]).tolist()]
  print(name,*[np.round(q[k],2) for k in ['mean','F-C','F-D','F-E']])
 failed=valid & (M[:, :,1]==0)
 common=failed.all(0)
 for label,mask in [('first_failed',failed),('shared_failed',np.tile(common,(4,1)))]:
  counts=[(int(m.sum()),int(M[k,m,4].sum())) for k,m in enumerate(mask)]
  print(label,counts)
  report[label]=counts
 ix=failed[3];delta=M[3,ix,4]-M[2,ix,4]
 report['recovery_F-E']=[float(delta.mean()),*np.quantile(np.random.default_rng(1729).choice(delta,(20000,len(delta))).mean(1),[.025,.975]).tolist()]
 print('recovery',report['recovery_F-E'],sum(delta>0),sum(delta<0))
 (H/'summary.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()

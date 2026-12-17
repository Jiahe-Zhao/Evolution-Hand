import os,sys
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from server import evaluate,root,Path,json,uuid,dump,sample
def test(pair):
 i,c=pair
 a=evaluate(c,'H54',i,False)
 return dict(hand='H54',stage='测试',g=0,parent='',digits=c['digits'],dof=a['dof'],rows=[a],stable=a['stable'],n=1,passN=a['all9'],score=a.get('mask','').count('1')/9,uid=i,sampleIndex=i)
if __name__=='__main__':
 home=Path('adaptive');home.mkdir(exist_ok=True)
 seed=73561
 stones=json.load(open('reference/stones.json'))
 assert stones==[sample('rock',42000+seed,i)['stone'] for i in range(96)]
 (home/'stones.json').write_text(json.dumps(stones))
 jobs=[]
 for k in range(4):
  c=dict(json.load(open('active-v2/validation-config.json')),seed=seed,useCEM=True,criticVersion=['v2','v3','v3','v3'][k],optimizeGrip=True,stageGrip=k>=2,adaptiveGrip=k==3,independentGripRng=True)
  j=dict(id=uuid.uuid4().hex,status='完成',config=c,rows=[],total=96)
  jobs.append(j)
  (home/f'{k}.id').write_text(j['id'])
 with ProcessPoolExecutor(max_workers=6) as ex:
  for n,r in enumerate(ex.map(test,[(i,j['config']) for i in range(96) for j in jobs])):
   j=jobs[n%4];j['rows'].append(r)
   assert r['rows'][0]['obj']['stone']==stones[n//4]
   if n%4==3:
    print(n//4+1,*(sum(x['passN'] for x in q['rows']) for q in jobs),flush=True)
    for q in jobs:(home/(q['id']+'.tmp')).write_bytes(dump(q))
 for j in jobs:(home/(j['id']+'.tmp')).replace(root/(j['id']+'.json'))

 (home/'index').write_text('0')
 Path('history.js').write_text('window.labExamples='+json.dumps([j['id'] for j in jobs]))

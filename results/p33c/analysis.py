from common import *
metrics=['all9','stable','load','push','twist']
def stages():
 a=read('training');summary=[]
 for k in range(1,7):
  for s in 'ER':
   v=[x for x in a if x['stage']==k and x['side']==s and x['role']=='new']
   if len(v)==36:summary.append(dict(stage=k,side=s,N=len(v)*16,stable=sum(q['stable'] for q in v),all9=sum(q['all9'] for q in v)))
 if summary:put('trend',summary)
 for v in summary:print(v['stage'],v['side'],round(v['all9']/v['N']*100,1))
 if len(summary)!=12 or not Path('archive6_6.csv').exists():return
 # A return from an earlier generation must be followed by a later archive choice.
 b=[x for x in a if x['role']=='recall' and x['last']<x['stage']-1]
 for v in b:
  z=next(z for z in arc(int(v['rep']),int(v['stage'])) if z['side']==v['side'] and z['name']==v['name'])
  v['leader']=int(z['role']=='leader')
 put('recalls',b)
 print('recalled',len(b),'led',sum(z['leader'] for z in b))
 for s in 'ER':
  print('training',s,[(q,sum(z['stable'] for z in a if z['role']==q and z['side']==s),sum(z['all9'] for z in a if z['role']==q and z['side']==s)) for q in ['leader','recall','new']])
 if not Path('lock6.json').exists():return
 lin=read('lineage')
 for v in lin:
  v['recalled']=sum(z['name']==v['name'] and z['side']==v['side'] for z in b)
 put('lineage',lin)
 print('origins',Counter((v['side'],v['born']) for v in lin),'recalled winners',sum(q['recalled']>0 for q in lin))
def blind():
 cohort=[];pairs=[];final=[];details=[]
 for r in R:
  scores=rows(r,8);records=raw(r,8)
  for t in T:
   g,h=[next(q for q in scores if q['side']==s and q['t']==t) for s in 'ER']
   A,B=[[q for q in records if q['side']==s and q['t']==t] for s in 'ER']
   common=[(x,y) for x,y in zip(A,B) if x['stable'] and y['stable']]
   assert all((x['h'],x['i'])==(y['h'],y['i']) for x,y in zip(A,B))
   v=[g['stable']-h['stable'],g['all9']-h['all9'],h['work']-g['work'],h['slip']-g['slip']]
   pairs.append(dict(rep=r,t=t,E=g['name'],R=h['name'],E9=g['all9'],R9=h['all9'],**{k:g[k]-h[k] for k in metrics},common=len(common),**{k:np.median([x[k]-y[k] for x,y in common]) for k in ['total_mJ','slip']},dominates=1 if min(v)>=0 and max(v)>0 else -1 if max(v)<=0 and min(v)<0 else 0))
   final.extend([g,h])
   for s,z in zip('ER',[A,B]):
    for c in [0,1,2,3]:
     a=z[c*32:c*32+32];assert len({w['h'] for w in a})==1
     details.append(dict(rep=r,t=t,side=s,shape=a[0]['h'],stable=sum(w['stable'] for w in a),all9=sum(w['all9'] for w in a)))
 put('shapes',details);put('pairs',pairs);put('finalists',final)
 print('dominance',Counter(z['dominates'] for z in pairs))
 for t in [0]+list(T):
  z=[v for v in pairs if not t or v['t']==t]
  for k in metrics+['total_mJ','slip']:
   s=stats([np.mean([x[k] for x in z if x['rep']==r])*(100/128 if k in metrics else 1) for r in R])
   E,F=[sum(x[k] for x in final if x['side']==side and (not t or t==x['t'])) if k in metrics else '' for side in 'ER']
   cohort.append(dict(t=t,metric=k,E=E,R=F,N=len(z)*128 if k in metrics else sum(x['common'] for x in z),**s))
   if t==0 or k=='all9':print(t,k,E,F,np.round(list(s.values())[:6],3))
 put('comparison',cohort)
 for q in H:
  print(q,[sum(v['all9'] for v in details if v['shape']==q and v['side']==side) for side in 'ER'])
 print('sd,total change',np.std([q['all9'] for q in pairs]))
if __name__=='__main__':
 stages()
 if Path('s6_8.json').exists():blind()

from evaluate import *
M=['all9','stable','load','push','twist']
def conditional_diff(a,b,k):
 matched=[(x,y) for x,y in zip(a,b) if x['stable'] and y['stable']]
 return len(matched),np.median([x[k]-y[k] for x,y in matched]) if matched else np.nan
def stats(v):
 x=np.array(v);assert len(x)==6
 center=x.mean();u=x.std(ddof=1)*2.5705818356/np.sqrt(len(x))
 null=np.array(list(itertools.product([-1,1],repeat=6)))@x
 return dict(mean=center,lo=center-u,hi=center+u,wins=sum(x>0),ties=sum(x==0),losses=sum(x<0),p=np.mean(abs(null)>=abs(x.sum())-1e-9))
def comparison():
 rows=[];details=[];phenotype=[];allrows=[]
 for r in R:
  a=get(r,8);b=get(r,8,True);allrows+=a
  for t in T:
   g={s:next(v for v in a if v['t']==t and v['side']==s) for s in 'ERI'}
   cases={s:[z for z in b if z['t']==t and z['side']==s] for s in 'ERI'}
   assert all(len(z)==128 for z in cases.values())
   for s in 'ER':
    v=g[s]
    for k in K:assert v[k]==next(q[k] for q in state(r,7)['sel'] if q['name']==v['name'])
    phenotype.append(dict(rep=r,t=t,side=s,name=v['name'],origin=v['name'][2:4],**{k:v[k] for k in M+['work','slip']+K}))
   u,w=g['E'],g['R']
   for s in 'ERI':
    assert [(v['h'],v['i']) for v in cases[s]]==[(v['h'],v['i']) for v in cases['E']]
   diff={j:u[j]-w[j] for j in M}
   n,work=conditional_diff(cases['E'],cases['R'],'total_mJ');_,slip=conditional_diff(cases['E'],cases['R'],'slip')
   v=[diff['all9'],diff['stable'],-u['work']+w['work'],-u['slip']+w['slip']]
   details.append(dict(rep=r,t=t,E=u['name'],R=w['name'],E9=u['all9'],R9=w['all9'],I9=g['I']['all9'],**diff,common=n,work=work,slip=slip,dominance=1 if min(v)>=0 and max(v)>0 else -1 if max(v)<=0 and min(v)<0 else 0))
 write('finalists',phenotype);write('details',details)
 for t in [0]+T:
  for key in M+['work','slip']:
   D=[d for d in details if not t or d['t']==t]
   scale=100/128 if key in M else 1
   v=[np.mean([d[key]*scale for d in D if d['rep']==r]) for r in R]
   stat=stats(v)
   if key in ['work','slip']:stat['wins'],stat['losses']=stat['losses'],stat['wins']
   rows.append(dict(t=t,metric=key,**stat,**{f'r{j}':v[j-1] for j in R}))
   if key in ['all9','stable'] or t==0:print(t,key,np.round(list(stats(v).values()),3))
  print('totals',t,[[int(sum(d[k] for d in allrows if d['side']==s and (d['t']==t or not t))) for k in M] for s in ['E','R','I']])
 write('comparison',rows)
 print('dominance',Counter(v['dominance'] for v in details),'origins',Counter(z['origin'] for z in phenotype))
def effects():
 data=[];rows=[]
 for r in R:
  a=get(r+10,9)
  assert len(a)==12
  for t in T:
   v=[q for q in a if q['t']==t]
   assert len(set(tuple(q[k] for k in K if k not in ['mount_mm','radius']) for q in v))==1
   for z in v:
    assert z['radius']==1-int(z['side'][3])*.08 and z['mount_mm']==-5*int(z['side'][1])
   for key in M:
    aa,bb,cc,dd=[next(q[key] for q in v if q['side']==s)/32*100 for s in ['M0D0','M0D1','M1D0','M1D1']]
    data.append(dict(rep=r,t=t,metric=key,neutral=aa,thin=bb,proximal=cc,both=dd,mount_effect=(cc+dd-aa-bb)/2,radius_effect=(bb+dd-aa-cc)/2,interaction=dd-bb-cc+aa))
 for t in [0]+T:
  for key in M:
   for effect in ['mount_effect','radius_effect','interaction']:
    a=[q for q in data if (t==0 or q['t']==t) and q['metric']==key]
    v=[np.mean([q[effect] for q in a if q['rep']==r]) for r in R]
    rows.append(dict(t=t,metric=key,parameter=effect,**stats(v)))
    if key in ['all9','stable'] and effect!='interaction':print(t,key,effect,np.round(list(stats(v).values()),2))
 write('factor_raw',data);write('factor',rows)
if __name__=='__main__':
 if Path('s16_9.csv').exists():effects()
 if Path('state6_8.json').exists():comparison()

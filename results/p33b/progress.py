from evaluate import *
def curve():
 a=[];stages=[]
 for k in range(1,7):
  if not all(Path(f'state{r}_{k}.json').exists() for r in R):continue
  for r in R:
   v=get(r,k)
   for t in T:
    for side in S:
     z=[q for q in v if q['t']==t and q['side']==side]
     new=[q for q in z if q['name'].startswith(f'U{r}{side}{k}_')]
     retained=[q for q in z if q not in new]
     assert len(new)==5 and len(retained)==3
     sel=state(r,k)['sel']
     for label,Q in [('new',new),('old',retained)]:
      a.append(dict(rep=r,stage=k,t=t,side=side,cohort=label,n=len(Q),keep=sum(q['name'] in [c['name'] for c in sel if c['side']==side] for q in Q),stable=sum(q['stable'] for q in Q)/8/len(Q),all9=sum(q['all9'] for q in Q)/8/len(Q),**{p:np.mean([q[p] for q in Q]) for p in K}))
  for s in S:
   b=[q for q in a if q['stage']==k and q['side']==s and q['cohort']=='new']
   stages.append(dict(stage=k,side=s,advance=sum(v['keep'] for v in b),**{u:np.mean([v[u] for v in b]) for u in ['all9','stable']+K}))
 if a:write('cohorts',a);write('trend',stages)
 for v in stages:print(v['stage'],v['side'],v['advance'],round(v['all9']*100,1),round(v['stable']*100,1))
if __name__=='__main__':curve()

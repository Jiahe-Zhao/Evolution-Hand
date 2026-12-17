from analysis import *
out=[]
for r,k in itertools.product(R,range(1,7)):
 a=arc(r,k-1);v=rows(r,k)
 for s,t in itertools.product('ABD',T):
  old=[q for q in a if q['side']==s and q['t']==t]
  new=[q for q in v if q['side']==s and q['t']==t and q['born']==k]
  out.append(dict(rep=r,k=k,side=s,t=t,nearest=np.mean([min(distance(u,w) for w in old) for u in new]),siblings=distance(*new),mean=np.mean([distance(u,w) for w in old for u in new])))
put('novelty',out)
for m in ['nearest','siblings','mean']:
 A,B,D=[np.array([np.mean([v[m] for v in out if v['side']==s and v['rep']==r]) for r in R]) for s in 'ABD']
 print(m,A.mean(),B.mean(),D.mean(),stats(D-B)['lo'],stats(D-B)['hi'])

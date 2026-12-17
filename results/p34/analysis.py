from check import *
def archives():
 trend=[];special=[];unique=[]
 for r,k in itertools.product(R,range(7)):
  if not Path(f'archive{r}_{k}.csv').exists():continue
  a=arc(r,k);raw0=raw(r,k)
  for s,t in itertools.product('ABCD',T):
   g=[v for v in a if v['t']==t and v['side']==s]
   assert len(g)==12+k*(2 if s in 'AB' else 4)
   labels=dict(rep=r,k=k,t=t,side=s)
   new=[z for z in raw0 if z['side']==(s if k else 'I') and z['t']==t and z['i']<2 and z['name'] in {v['name'] for v in g if v['born']==k}]
   assert len(new)==(96 if k==0 else 16 if s in 'AB' else 32)
   leader=next(v for v in g if v['role']=='leader')
   X=np.array([genes(v) for v in g])/span
   dist=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)/np.sqrt(8)
   trend.append(dict(**labels,new9=np.mean([z['all9'] for z in new]),stable=np.mean([z['stable'] for z in new]),leader=leader['name'],lower=leader['lower9'],diversity=dist[np.triu_indices(len(g),1)].mean(),n=len(g)))
   for v in g:
    if v['role']=='leader':unique.append(v)
   pool=[v for v in g if v['held']>=3]
   if pool:
    for goal in ['energy','motion','lowerStable']:
     v=min(pool,key=lambda v:v[goal]*(-1 if goal=='lowerStable' else 1));special.append(dict(**labels,objective=goal,name=v['name'],value=v[goal],trials=v['trials'],held=v['held']))
   qual=[i for i,v in enumerate(g) if v['lower9']>=.7*leader['lower9'] and v['held']>=3]
   chosen=[g.index(leader)]
   for j in range(2):
    rest=[i for i in qual if i not in chosen]
    if not rest:break
    i=max(rest,key=lambda i:min(dist[i,chosen]))
    special.append(dict(**labels,objective=f'diverse{j+1}',name=g[i]['name'],value=min(dist[i,chosen]),trials=g[i]['trials'],held=g[i]['held']))
    chosen.append(i)
 put('trend',trend);put('leaders',unique);put('special',special)
def report():
 score=[];shape=[];overall=[];summary=[];rel=read('reliability');trend=read('trend')
 for r in R:
  b=raw(r,8)
  for s,t in itertools.product('ABCD',T):
   g=[v for v in b if v['side']==s and v['t']==t]
   assert len(g)==128
   def val(z):return dict(n=len(z),success=sum(a['all9'] for a in z),**{k:np.mean([a[k] for a in z])*100 for k in ['all9','stable','load','push','twist']})
   def match(a):return a['side']==s and a['t']==t and a['rep']==r
   score.append(dict(rep=r,t=t,side=s,name=g[0]['name'],**val(g),agree=100*next(a['half_agree'] for a in rel if match(a)),diversity=next(a['diversity'] for a in trend if match(a) and a['k']==6)))
   for h in H:
    q=[a for a in g if a['h']==h];assert len(q)==32
    shape.append(dict(rep=r,t=t,side=s,h=h,**val(q)))
 for t in (0,*T):
  def select(s):return [v for v in score if v['side']==s and (not t or v['t']==t)]
  for s in 'ABCD':
   z=select(s);overall.append(dict(t=t,side=s,n=sum(v['n'] for v in z),success=int(sum(v['success'] for v in z)),**{m:np.mean([v[m] for v in z]) for m in ['all9','stable','load','push','twist','agree','diversity']}))
  for m in ['all9','stable','diversity','agree']:
   A,B,C,D=[np.array([np.mean([v[m] for v in select(s) if v['rep']==r]) for r in R]) for s in 'ABCD']
   for label,x in zip(['D-C','B-A','D-B','C-A','adaptive','evolution','interaction'],[D-C,B-A,D-B,C-A,(D-B+C-A)/2,(D-C+B-A)/2,D-C-B+A]):
    summary.append(dict(t=t,metric=m,contrast=label,**stats(x),holm=''))
 p=0
 for j,v in enumerate(sorted(summary[:4],key=lambda x:x['p'])):
  p=max(p,min(1,(4-j)*v['p']));v['holm']=p
 put('blind',score);put('shape',shape);put('overall',overall);put('comparison',summary)
 for v in overall:print(v['t'],v['side'],v['success'],*(round(v[k],4) for k in ['all9','stable','agree','diversity']))
 for v in summary[:7]:print(v['contrast'],*(round(v[k],4) for k in ['delta','lo','hi','pos','neg','p']),v['holm'])
if __name__=='__main__':
 import sys
 archives()
 if 'full' in sys.argv:report()

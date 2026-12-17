from check import *
def distance(x,y):return np.sqrt(np.mean(((genes(x)-genes(y))/span)**2))
def training():
 parents=[];trend=[]
 for r,k in itertools.product(R,range(7)):
  if not Path(f's{r}_{k}.json').exists():continue
  arch=arc(r,k-1) if k else []
  current=rows(r,k)
  for s,t in itertools.product('ABD',T):
   tag=dict(rep=r,k=k,side=s,t=t)
   new=[v for v in current if v['born']==k and v['side'] in (s,'I') and v['t']==t]
   assert len(new)==(2 if k else 12)
   g=[v for v in arch if v['side']==s and v['t']==t]
   a=g+new;assert len(a)==12+2*k
   X=np.array([genes(v)/span for v in a])
   d=np.sqrt(np.mean((X[:,None,:]-X[None,:,:])**2,axis=2))
   trend.append(dict(**tag,new9=np.mean([v['all9']/16 for v in new]),stable=np.mean([v['stable']/16 for v in new]),diversity=d[np.triu_indices(len(a),1)].mean(),n=len(a)))
   if not k or s=='A':continue
   lead=next(x for x in g if x['role']=='leader');old=next(x for x in g if x['role']=='recall')
   candidates=[v for v in g if v!=lead and v['held']>=3 and v['lower9']>=.7*lead['lower9']]
   partner=next(v for v in g if v['name']==new[0]['b'])
   assert all(v['a']==lead['name'] and v['b']==partner['name'] for v in new)
   if s=='B' or not candidates:assert partner==old
   else:assert partner in candidates and abs(distance(lead,partner)-max(distance(lead,v) for v in candidates))<1e-9
   parents.append(dict(**tag,a=lead['name'],b=partner['name'],recall=old['name'],eligible=len(candidates),changed=int(old!=partner),distance=distance(lead,partner),usual=distance(lead,old),partner_lower=partner['lower9'],usual_lower=old['lower9']))
 put('trend',trend)
 if parents:put('parents',parents)
 return parents,trend
def report():
 parents,trend=training();scores=[];group=[];compare=[];shape=[]
 assert len(parents)==360 and len(trend)==630
 for r in R:
  b=raw(r,8);a=rows(r,8)
  for s,t in itertools.product('ABD',T):
   def match(v):return v['side']==s and v['t']==t and v.get('rep',r)==r
   v=next(v for v in a if match(v))
   z=[w for w in trend if match(w)]
   scores.append(dict(rep=r,side=s,t=t,name=v['name'],born=v['born'],n=128,success=v['all9'],all9=v['all9']*100/128,stable=v['stable']*100/128,diversity=z[-1]['diversity'],new9=np.mean([w['new9'] for w in z[1:]])*100,parent=np.mean([w['distance'] for w in parents if match(w)]) if s!='A' else 0))
   for h in H:
    q=[v for v in b if match(v) and v['h']==h];assert len(q)==32
    shape.append(dict(rep=r,side=s,t=t,h=h,n=32,success=sum(v['all9'] for v in q)))
 for t in (0,*T):
  def select(s):return [v for v in scores if v['side']==s and (not t or v['t']==t)]
  metrics=['all9','stable','diversity','new9','parent']
  for s in 'ABD':
   z=select(s);group.append(dict(t=t,side=s,n=len(z)*128,success=sum(v['success'] for v in z),**{m:np.mean([v[m] for v in z]) if m!='parent' or s!='A' else '' for m in metrics}))
  for m in metrics:
   A,B,D=[np.array([np.mean([v[m] for v in select(s) if v['rep']==r]) for r in R]) for s in 'ABD']
   for label,x in [('D-B',D-B),('D-A',D-A),('B-A',B-A)]:
    if m=='parent' and label!='D-B':continue
    compare.append(dict(t=t,metric=m,contrast=label,**stats(x),holm=''))
 p=0
 for j,v in enumerate(sorted(compare[:3],key=lambda x:x['p'])):
  p=max(p,min(1,(3-j)*v['p']));v['holm']=p
 put('blind',scores);put('overall',group);put('comparison',compare);put('shape',shape)
 for v in group:print(*v.values())
 for v in compare[:13]:print(v['metric'],v['contrast'],*[round(v[k],5) for k in ('delta','lo','hi','pos','neg','p')])
if __name__=='__main__':report()

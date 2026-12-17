from common import *
from math import comb
def load(f):return json.load(open(f+'.json'))
def exact(x,y):
 n=x+y
 return min(1.,2*sum(comb(n,i) for i in range(min(x,y)+1))/2**n)
def analyze():
 details=[];counts=[];ranks=[];conditions=set()
 for r in R:
  if not Path(f'replay{r}.csv').exists():break
  source=lambda k:load(f'original/s{r}_{k}')['rows']
  a=[v for k in range(7) for v in source(k) if v['born']==k]
  lock=load(f'lock{r}');assert len(lock)==9
  replay=read(f'replay{r}')
  expected=[]
  for k,n in [(1,160),(2,256)]:
   tag=f'r{r}_{k}';summary=load(tag);raw0=read(tag)
   names={v['name'] for v in a} if k==1 else {v[m] for v in lock for m in ['original','best','fin']}
   assert set(summary)==names and len(raw0)==len(names)*n
   bank=36100+r*10+k;O=load(str(bank));assert len(O)==n
   grid=[(o['shape'],o['i']) for o in O]
   assert set(grid)==set(itertools.product(H,range(n//4)))
   for o in O:
    key=tuple(o['pos']+[o['mass'],o['mu']]);assert key not in conditions and o['seed']==bank;conditions.add(key)
   data=defaultdict(dict)
   for z in raw0:
    assert int(z['mask']=='111111111')==z['all9']<=z['stable']<=z['valid']
    data[z['name']][z['h'],z['i']]=z
   for t in T:
    for stable,ok in [(1,1),(1,0),(0,0)]:
     q=[x for x in raw0 if x['t']==t and x['stable']==stable and x['all9']==ok and x['valid']==1]
     expected.extend((bank,x['name'],x['h'],x['i']) for x in q[::37][:3])
   for v in replay:
    if v['bank']==bank:
     z=data[v['name']][v['shape'],v['i']];assert z['mask']==v['mask'] and z['stable']==v['stable']
   for name,q in data.items():
    assert set(q)==set(grid)
    u=[v for v in q.values() if v['stable']]
    assert summary[name]==[sum(v['all9'] for v in q.values()),len(u),*[-np.median([v[m] for v in u]) if u else -1e6 for m in ('total_mJ','slip')]]
   if k==1:rank=summary
   counts.append(dict(rep=r,phase=k,models=len(names),trials=len(raw0)))
  assert expected==[(v["bank"],v["name"],v["shape"],v["i"]) for v in replay]
  for v,old in zip(lock,load(f'original/lock{r}')):
   s,t,o,f,b=[v[m] for m in ['side','t','original','fin','best']]
   g=[u['name'] for u in a if u['side'] in ('I',s) and u['t']==t]
   finals=[u for u in source(7) if u['side']==s and u['t']==t]
   assert o==old['name']==win(finals)['name'] and v['finalists']==[x['name'] for x in finals]
   assert len(g)==24 and v['rank']==sorted(g,key=rank.get,reverse=True)
   assert f==max(v['finalists'],key=rank.get) and b==v['rank'][0]
   for i,name in enumerate(v['rank']):
    ranks.append(dict(rep=r,side=s,t=t,name=name,position=i+1,original=int(name==o),finalist=int(name in v['finalists']),success=rank[name][0]))
   x,y,z=[np.array([data[name][j]['all9'] for j in grid]) for name in (o,f,b)]
   gain=int(sum(z>x));loss=int(sum(z<x))
   details.append(dict(rep=r,side=s,t=t,original=o,fin=f,best=b,position=v['rank'].index(o)+1,topTie=int(rank[o][0]==rank[b][0]),outside=int(b not in v['finalists']),screen=(rank[b][0]-rank[o][0])*100/160,old=x.mean()*100,three=y.mean()*100,full=z.mean()*100,final=(y-x).mean()*100,shortlist=(z-y).mean()*100,total=(z-x).mean()*100,gain=gain,loss=loss,p=exact(gain,loss),holm=0))
 if not details:return
 p=0
 for i,v in enumerate(sorted(details,key=lambda a:a['p'])):
  p=max(p,min(1,v['p']*(len(details)-i)));v['holm']=p
 put('pools',details);put('ranks',ranks);put('counts',counts)
 print('trials',sum(v['trials'] for v in counts),'pools',len(details))
 if len(details)<90:return
 result=[];means=[]
 for group in ['all','A','B','D',4,5,6]:
  g=[v for v in details if group in ('all',v['side'],v['t'])]
  m=dict(group=group,**{k:np.mean([v[k] for v in g]) for k in ['old','three','full','screen','total']},outside=sum(v['outside'] for v in g),top=sum(v['position']==1 for v in g),tied=sum(v['topTie'] for v in g),top3=sum(v['position']<=3 for v in g),median=np.median([v['position'] for v in g]),wins=sum(v['total']>0 for v in g),losses=sum(v['total']<0 for v in g))
  print(group,*[round(v,3) for v in list(m.values())[1:]]);means.append(m)
  for metric in ['total','final','shortlist']:
   q=stats([np.mean([v[metric] for v in g if v['rep']==r]) for r in R])
   result.append(dict(group=group,metric=metric,**q))
   if group=='all':print(metric,*list(q.values())[:6])
 put('means',means);put('comparison',result)
 print('Holm',sum(v['holm']<.05 for v in details))
if __name__=='__main__':analyze()

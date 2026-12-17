from morphlab.p34init import *
def edge(x,n,s):
 p=x/n
 return float((p+.5/n+s*np.sqrt(p*(1-p)/n+.25/n**2))/(1+1/n))
def score(a):return (a['lower9'],a['lowerStable'],-a['energy'],-a['motion'])
def record(v,side):
 return dict(spec(v['t'],v['name'],E.gene(v),v['a'],v['b']),side=side,born=v['born'])
def archive(r,k):
 # k is the last closed training bank. Profiles never ingest validation or test scores.
 data=defaultdict(list);info={};previous={}
 for i in range(k+1):
  for v in read(r,i)['rows']:info[v['name']]=v
  for a in csv.DictReader(open(folder/f's{r}_{i}raw.csv')):
   for side in ('ABCD' if i==0 else a['side']):
    data[side,a['name']].append(a);previous[side,a['name']]=i
 by=defaultdict(list)
 for (s,name),rows in data.items():
  v=info[name];n=len(rows);ok=[q for q in rows if int(q['stable'])];x=sum(int(q['all9']) for q in rows)
  by[s,v['t']].append(dict(record(v,s),rep=r,through=k,last=previous[s,name],trials=n,success=x,held=len(ok),
    lower9=edge(x,n,-1),upper9=edge(x,n,1),lowerStable=edge(len(ok),n,-1),
    energy=np.median([float(q['total_mJ']) for q in ok]) if ok else 1e6,motion=np.median([float(q['slip']) for q in ok]) if ok else 1e6))
 return by
def shortlist(c,k):
 vec=np.array([[z['lower9'],z['lowerStable'],-z['energy'],-z['motion']] for z in c])
 dom=(vec[:,None,:]>=vec[None,:,:]).all(2)&(vec[:,None,:]>vec[None,:,:]).any(2)
 for j,v in enumerate(c):v.update(front=int(not dom[:,j].any()),role='reserve')
 lead=max(c,key=score);lead['role']='leader'
 others=[z for z in c if z is not lead]
 if k<6:
  eligible=[z for z in others if z['last']<k] or others
  challenger=max(eligible,key=lambda z:(z['upper9'],z['lowerStable'],-z['energy']));challenger['role']='recall'
  return [lead,challenger]
 runner=max(others,key=score);runner['role']='runner'
 alt=[z for z in others if z is not runner];cut=.7*max(z['lower9'] for z in alt)
 good=[z for z in alt if z['front'] and z['lower9']>=cut and z['held']>=3]
 extra=min(good,key=lambda z:(z['energy'],z['motion'])) if good else max(alt,key=score)
 extra['role']='alternative'
 return [lead,runner,extra]
def advance(pool,r,k):
 if file(r,k).exists():return
 group=[];fail=[]
 if k<=7:
  by=archive(r,k-1)
  for side in 'ABCD':
   parents={t:shortlist(by[side,t],k-1) for t in TS}
   group.extend(record(z,side) for t in TS for z in parents[t])
   if k<=6:
    new,f=propose(pool,r,k,side,parents);group+=new;fail+=f
  E.dump(f'archive{r}_{k-1}',[v for g in by.values() for v in g])
 else:
  group=json.loads((folder/f'lock{r}.json').read_text())
 adaptive(pool,r,k,group,fail) if k<=6 else trial(pool,r,k,group,fail)
def lock():
 for r in RS:
  a=read(r,7)['rows'];group=[]
  for s in 'ABCD':
   for t in TS:
    q=max([v for v in a if v['t']==t and v['side']==s],key=lambda v:(v['all9'],v['stable'],-v['work'],-v['slip']))
    group.append(record(q,s))
  p=folder/f'lock{r}.json'
  if p.exists():assert json.loads(p.read_text())==group
  else:p.write_text(json.dumps(group))
def adaptive(pool,r,k,group,fail):
 tag=f's{r}_{k}';seed=34100+r*10+k;O=E.bank(pool,seed,6);st=time.time()
 by=defaultdict(list);acc=defaultdict(list);raw=[];log=[]
 for v in group:by[v['side'],v['t']].append(v)
 def run(tasks):
  for a in pool.map(scored,tasks,chunksize=1):
   raw.append(a);acc[a['side'],a['name']].append(a)
 def tasks(v,i,j):return [(v['side'],v['t'],v['name'],o) for o in O[i*4:j*4]]
 run([a for v in group for a in tasks(v,0,4 if v['side'] in 'AB' else 2)])
 for j in range(4):
  todo=[]
  for (s,t),g in by.items():
   if s in 'AB':continue
   def stats(v):
    z=acc[s,v['name']];n=len(z);x=sum(a['all9'] for a in z)
    l,h=edge(x,n,-1),edge(x,n,1)
    return (l+h)/2,(h-l)/2,n,x,v
   q=sorted(map(stats,g),key=lambda a:-a[0])
   cut=(q[1][0]+q[2][0])/2
   mid,w,n,x,v=max(q,key=lambda a:(a[1]-abs(a[0]-cut),a[1],-a[2],a[4]['name']))
   log.append(dict(rep=r,stage=k,side=s,t=t,step=j,name=v['name'],n=n,x=x,center=mid,half=w,boundary=cut))
   todo.extend(tasks(v,2+j,3+j))
  run(todo)
 E.dump(tag+'alloc',log);E.dump(tag+'raw',raw);rows=[]
 for v in group:
  z=acc[v['side'],v['name']];u=[a for a in z if a['stable']]
  rows.append(dict(v,rep=r,stage=k,bank=seed,N=len(z),**{j:sum(x[j] for x in z) for j in ['valid','stable','all9','load','push','twist']},work=np.median([x['total_mJ'] for x in u]) if u else 1e6,slip=np.median([x['slip'] for x in u]) if u else 1e6))
 assert len(raw)==768
 E.dump(tag,rows)
 p=file(r,k);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(rows=rows,fail=fail)));tmp.replace(p)
 print(tag,len(raw),round(time.time()-st,1),flush=True)

if __name__=='__main__':
 init()
 with Pool(24) as pool:
  for k in range(1,9):
   if k==8:lock()
   for r in RS:advance(pool,r,k)

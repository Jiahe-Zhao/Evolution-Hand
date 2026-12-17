import numpy as np,csv,json
from collections import Counter,defaultdict
def read(n):return list(csv.DictReader(open(n+'.csv')))
def write(n,rows):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def key(r):return (int(r['t']),r['shape'],int(r['i']))
old={key(r):r for f in ['main200','topo200'] for r in read(f) if r['mode']=='B' and r['res']=='equal'}
ts=[4,5,6];hs=['sphere','cylinder','box','rock']
tests='still load15 load20 X+ X- Y+ Y- T+ T-'.split()
def med(a,k):return round(float(np.median([float(r[k]) for r in a])),4) if a else ''
def summary():
 totals=[];pairs=[];modes=[];raw=[];rng=np.random.default_rng(3210)
 for file,N in [('main',200),('fresh',64)]:
  G=defaultdict(dict)
  for r in read(file):
   k=key(r);assert r['test'] not in G[k];G[k][r['test']]=r
   if r['valid']=='0':assert r['passed']=='0';continue
   assert int(r['passed'])==(int(r['ms'])==500 and float(r['depth'])<=.8 and float(r['slip'])<=10 and float(r['drift'])<=1 and int(r['contact_ms'])>=90)
   if r['support']:
    assert abs(sum(float(r[j+'_share']) for j in ['palm','thenar','thumb','mirror','digits'])-float(r['support']))<1e-8
  assert set(G)=={(t,h,i) for t in ts for h in hs for i in range(N)}
  S={}
  for k,g in sorted(G.items()):
   t,h,i=k;r=g['base'];p=int(r['passed']);assert sorted(g)==sorted(['base']+tests*p)
   if file=='main':
    assert old[k]['reason']==r['reason'] and old[k]['ok']==r['legacy']
    if int(r['valid']):assert abs(float(old[k]['slip'])-float(r['slip']))<1e-6
   z=dict(bank=file,t=t,h=h,i=i,legacy=int(r['legacy']),stable=p)
   z.update({j:int(g[j]['passed']) if p else 0 for j in tests})
   z['push']=min(z[j] for j in tests[3:7]);z['twist']=min(z[j] for j in tests[7:])
   z['twist10']=int(z['twist'] and max(float(g[j]['delta_deg']) for j in tests[7:])<=10)
   z['all9']=min(z[j] for j in tests)
   for j in ['total_mJ','work_mJ','slip','tangent_mm','palm','dual','wrap','twoTouch','palm_share','mirror_share','thumb_share','digits_share','thenar_share']:z[j]=r[j] if p else ''
   S[k]=z;raw.append(z)
  A=list(S.values());ms=list(A[0])[4:];ms=ms[:ms.index('total_mJ')]
  common={(h,i) for h in hs for i in range(N) if all(S[t,h,i]['stable'] for t in ts)}
  for t in ts:
   B=[r for r in A if r['t']==t]
   for h in ['all','common']+hs:
    b=[r for r in B if h=='all' or h==r['h'] or (h=='common' and (r['h'],r['i']) in common)]
    w=[r for r in b if r['stable']]
    l=dict(bank=file,t=t,subset=h,N=len(b),**{j:sum(r[j] for r in b) for j in ms},**{j:med(w,j) for j in ['total_mJ','work_mJ','slip','tangent_mm']},**{j:sum(int(r[j]) for r in w) if j not in ('dual','twoTouch') or t==6 else '' for j in ['palm','wrap','dual','twoTouch']})
    totals.append(l)
    if h=='all' or (h=='common' and file=='main'):print(*l.values())
   w=[r for r in B if r['stable']]
   for j in ['palm','dual','wrap','twoTouch','none']:
    if t!=6 and j in ['dual','twoTouch']:continue
    for val in [0,1]:
     a=[r for r in w if (int(r[j]) if j!='none' else int(not any(r[g]=='1' for g in ['palm','dual','wrap'])))==val]
     modes.append(dict(bank=file,t=t,mode=j,flag=val,N=len(a),**{k:sum(r[k] for r in a) for k in ['load20','push','twist','all9']},slip=med(a,'slip')))
  for t in [4,6]:
   for j in ['stable','load20','push','twist','all9']:
    d=np.array([[S[t,h,i][j]-S[5,h,i][j] for i in range(N)] for h in hs])
    boot=sum(rng.choice(v,(5000,N)).sum(1) for v in d)*25/N
    lo,hi=np.percentile(boot,[2.5,97.5])
    pairs.append(dict(bank=file,t=t,ref=5,metric=j,pp=d.mean()*100,lo=lo,hi=hi))
 write('summary32',totals);write('pairs32',pairs);write('modes32',modes);write('scores32',raw)
if __name__=='__main__':summary()

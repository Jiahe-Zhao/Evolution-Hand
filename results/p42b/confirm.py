from analysis import *
br=[v for p in Path('.').glob('brake*_*.csv') for v in load(p)]
assert len(br)==36000
for v in br:
 k=id4(v)+(int(v['budget']),)
 assert v['chosen']==D[k+(3,)]['chosen'] and k+(5,) not in D
 assert v['all9']==str(int(v['mask']=='111111111'))<=v['stable']
 if v['stable']=='1':assert float(v['depth'])<=.8 and float(v['slip'])<=10 and float(v['drift'])<=1 and int(v['contact'])>=90 and v['stop']=='1199'
 D[k+(5,)]=v
result=[];check=[]
for n in N:
 for c in [2,3,4,5]:
  x=arr(c,n)
  for label,lo,hi in [('all',0,12000),('confirm',4000,12000),('dev',0,4000)]:
   a=x[lo:hi]
   result.append(dict(group=label,budget=n,mode=c,N=len(a),**dict(zip(['static','stable','pass9','depth','slip','feedback'],a.sum(0)))))
   if label=='confirm' and c in (4,5):
    for i,m in enumerate(['stable','pass9','depth','slip'],1):
     d=(a-X[n,3][lo:hi])[:,i].reshape(8,50,20)
     w=d.mean(2)[np.arange(8)[None,:,None],idx[:,:8,:]].mean((1,2))*100
     check.append(dict(budget=n,mode=c,metric=m,delta=d.mean()*100,lo=np.percentile(w,2.5),hi=np.percentile(w,97.5)))
put('feedback',result);put('confirm',check)
joint={id4(v):v for v in load('combo.csv')}
assert set(joint)=={k for k,v in extra.items() if int(v['k'])>=0}
tot=[]
for n in N:
 for g in ('all','confirm','F2','confirmF2'):
  v=[joint[k] if k in joint and int(joint[k]['chosen'])<n else D[k+(n,5)] for k in keys if ('confirm' not in g or k[0]>1) and ('F2' not in g or k[3][1]=='2')]
  for a in v:
   assert a['all9']==str(int(a['mask']=='111111111'))<=a['stable']
   if a['stable']=='1':assert float(a['depth'])<=.8 and float(a['slip'])<=10 and float(a['drift'])<=1 and int(a['contact'])>=90 and a['stop']=='1199'
  tot.append(dict(group=g,budget=n,n=len(v),**dict(zip(['static','stable','pass9','depth','slip','feedback'],np.array(list(map(vec,v))).sum(0)))))
put('combined',tot)

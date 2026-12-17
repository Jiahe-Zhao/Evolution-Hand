from common import *
a=read('ranks');out=[]
for r,s,t in itertools.product(R,'ABD',T):
 z=[v for v in a if v['rep']==r and v['side']==s and v['t']==t]
 x=next(v['success'] for v in z if v['original'])
 y=np.mean([v['success'] for v in z])
 out.append(dict(rep=r,side=s,t=t,champ=x/1.6,average=y/1.6,delta=(x-y)/1.6))
put('baseline',out)
print(np.mean([v['champ'] for v in out]),np.mean([v['average'] for v in out]),sum(v['delta']>0 for v in out),stats([np.mean([v['delta'] for v in out if v['rep']==r]) for r in R]))

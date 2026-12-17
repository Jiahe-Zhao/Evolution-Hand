from morphlab.grid72 import *
import morphlab.budgetaudit as ba
ba.out=root
def extra(a):
 F=a[:,32:51]
 zones=np.stack([F[:,4*i+1:4*i+4].sum(1) for i in range(4)]+[F[:,16:].sum(1),F[:,[0,4,8,12]].sum(1)],1)
 low=((zones>.01).sum(1)<2)
 return dict(dual_gap_ms=int(sum(low)),dual_gap_pct=100*low.mean(),p99_N=np.percentile(F.sum(1),99))
def check(n):
 r=ba.audit(n);a=np.load(root/(n+'.npy'));r.update(extra(a))
 return r
if __name__=='__main__':
 p=sorted(read(root/'progress.csv'),key=lambda a:(int(a['w']),int(a['r'])))
 valid=[r['name'] for r in p if int(r['returns'])]
 with Pool(10) as pool:res=pool.map(check,valid)
 write('verified.csv',res);firsts=[];hist=[]
 for r in p:
  n=r['name'];v=next((v for v in res if v['name']==n),{})
  if int(r['swaps']):firsts.extend(read(root/(n+'_first.csv')))
  if v:hist.extend(read(root/(n+'.csv')))
  for k in res[0]:
   if k!='name':r[k]=v.get(k,'')
  print(n,r['w'],r['r'],r['swaps'],r['returns'],*[round(float(r[k]),2) if v else '-' for k in ['tilt','peak_N','loss_ms','loss_pct','dual_gap_pct']])
 write('grid.csv',p);write('first.csv',firsts);write('history.csv',hist)

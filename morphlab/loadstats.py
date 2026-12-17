from morphlab.loadproof import *
from collections import Counter,defaultdict
from scipy.stats import spearmanr,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=read(out/'loads.csv');b=read(out/'proof.csv')
controls=[r for r in a if r['mode']=='control'];valid=[key(r) for r in controls if r['reason']=='ok']
assert len({k[:3] for k in valid})==len(valid)
assert set(key(r)[:3] for r in controls)==set(selected)
D={(key(r),r['mode'],float(r['level'])):r for r in a+b if r['mode']!='control'}
assert len(D)==len(a+b)-len(controls)
groups=[[modes[1]],modes[2:4],modes[4:6],modes[6:8],modes[8:]]
labels=['added_N','shear_N','normal_N','torsion_mNm','offset_N']
def write(name,head,rows):
 with open(out/name,'w') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
V=[k for k in valid if k[0]!='H00'];print('jobs valid',len(jobs),len(valid),len(V),'all trials',len(a),len(b),Counter(r['reason'] for r in controls))
limits={};directions=[];fail=[];summary=[];proof={};unloaded={}
for k in valid:
 lim={}
 for mode in modes[1:]:
  passed=0;stop='cap'
  for L in levels:
   r=D[k,mode,L]
   if r['reason']!='ok':stop=r['reason'];break
   passed=L
  lim[mode]=passed
  if k[0]!='H00':fail.append(stop)
  directions.append([*k,mode,passed,stop,*[D[k,mode,t]['reason'] for t in [.25,.5]]])
 limits[k]=np.array([min(lim[h] for h in g) for g in groups])*[1,1,1,10,1]
 for L in [.25,.5]:
  proof[k,L]=[int(all(D[k,h,L]['reason']=='ok' for h in g)) for g in groups]
 summary.append([*k,*limits[k],*proof[k,.25],*proof[k,.5]])
print('stop',Counter(fail))
print('nonmonotone',sum(r['reason']=='ok' and r['hand']!='H00' for r in b),sum(r['hand']!='H00' for r in b))
write('directions.csv',['name','shape','mm','code','mode','level','stop','test025','test050'],directions)
write('limits.csv',['name','shape','mm','code',*labels,*['test025_'+s for s in labels],*['test050_'+s for s in labels]],summary)
for n in hands:
 print(n,[r for r in summary if r[0]==n and r[1]=='cylinder' and r[2]==50])
for h,d in [('All',0),*bank]:
 ks=[k for k in V if h=='All' or k[1:3]==(h,d)]
 print(h,d,len(ks),np.median([limits[k] for k in ks],axis=0),*[np.sum([proof[k,t] for k in ks],axis=0) for t in [.25,.5]])
for mode in modes[1:]:print(mode,sum(D[k,mode,.5]['reason']=='ok' for k in V))
rank=read('results/pinch/rank.csv');names=[r['name'] for r in rank];assert len(names)==91
scores=[];rel={}
for obj in bank:
 ks=[k for k in V if k[1:3]==obj]
 scores_obj=np.array([limits[k] for k in ks])
 for j,k in enumerate(ks):rel[k]=(rankdata(scores_obj,axis=0)[j]-.5)/len(ks)
for n in names:
 ks=[k for k in valid if k[0]==n]
 if not ks:scores.append([n,0]+[None]*15);continue
 v=np.median([limits[k] for k in ks],axis=0)
 p=np.sum([proof[k,.5] for k in ks],axis=0)
 scores.append([n,len(ks),*v,*p,*([None]*5 if n=='H00' else np.mean([rel[k] for k in ks],axis=0))])
write('hands.csv',['name','baseline_objects',*labels,*['test050_'+s for s in labels],*['rank_'+s for s in labels]],scores)
print('coverage',Counter(r[1] for r in scores if r[0]!='H00'))
R={r['name']:r for r in rank}
sel=[r for r in scores if r[0] not in hands and r[1]>=4]
M=np.array([[float(R[r[0]][j]) for j in ['opposition','wrap','total']]+list(r[-5:]) for r in sel])
print('paired',len(sel));print(spearmanr(M).statistic.round(2))
write('correlations.csv',['metric',*labels],[[l,*row[3:]] for l,row in zip(['opposition','wrap','pinch',*labels],spearmanr(M).statistic)])
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
C=[]
for h,d in bank:
 ks=[k for k in V if k[1:3]==(h,d)];C.append(np.mean([proof[k,.5] for k in ks],axis=0))
C=np.array(C);ax.imshow(C,cmap='GnBu',vmin=0,vmax=1)
for (i,j),v in np.ndenumerate(C):ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v>.58 else '#163444')
ax.set_xticks(range(5),['Load','X','Y','Twist','Offset']);ax.set_yticks(range(6),[f'{h} {d}' for h,d in bank]);ax.set_title('Pass at 0.5 N or 5 mNm / both signs')
for j,name in enumerate(['Load','X','Y','Twist','Offset']):
 bx.plot(levels,[np.mean([limits[k][j]>=L*(10 if j==3 else 1) for k in V]) for L in levels],marker='.',label=name)
bx.set_xscale('log',base=2);bx.set_xticks(levels[::2],['.0625','.25','.5','1','2','4']);bx.grid(alpha=.2);bx.legend();bx.set(title='Passed all steps through level',xlabel='Added N  /  twist = level x 10 mNm',ylabel='Fraction of baseline grasps')
fig.savefig(out/'report.png',dpi=150)

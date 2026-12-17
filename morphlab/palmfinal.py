from morphlab.palmbatch import *
from collections import Counter
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(file):return list(csv.DictReader(open(file)))
pilot=read(root/'pilot.csv');batch=read(root/'adjusted.csv')
assert len(batch)==5400 and len(pilot)==240
key=lambda r:tuple(r[x] for x in header[:4])
assert len(set(map(key,batch)))==5400
assert all(r in batch for r in pilot if r['name']!='H00')
O={r['name']:int(r['passed']) for r in read('results/rank90/rank.csv')}
allrows=batch+[r for r in pilot if r['name']=='H00']
stats=[]
for n in O:
 a=[r for r in allrows if r['name']==n]
 assert {key(r)[1:] for r in a}=={(h,str(D),k) for (h,D),v in bank.items() for k in v.split()}
 ok=[r for r in a if r['passed']=='1']
 counts=[sum((r['shape'],int(r['mm']))==c for r in ok) for c in bank]
 stats.append([n,int(n in hands),O[n],sum(i>0 for i in counts),len(ok),*counts,sum(int(r['palmMs'])>=450 for r in ok),sum(int(r['palmMs'])==500 for r in ok)])
stats.sort(key=lambda r:(-r[3],-r[4],r[0]))
with open(root/'finalrank.csv','w') as f:
 w=csv.writer(f);w.writerow('name tuned opposition coverage passed ball30 ball50 ball70 cyl30 cyl50 cyl70 contact450 contact500'.split());w.writerows(stats)
for i,r in enumerate(stats):
 if i<6 or r[1]:print(i+1,*r)
for group in [[r for r in stats if r[0]!='H00'],[r for r in stats if not r[1]]]:
 a=np.array([r[2:] for r in group]);print(len(group),Counter(a[:,1]),a.sum(0),np.sum(a>0,0),spearmanr(a[:,0],a[:,2]))
print(Counter(r['reason'] for r in batch))
sel=read(root/'selected.csv')
for k in ['peak','slip','palmUp','totalUp','palmMs']:
 a=[float(r[k]) for r in sel];print(k,min(a),max(a))
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
for n,t,o,c,p,*_ in stats:
 ax.scatter(o,p,color='#e77640' if t else '#027978',s=65 if t else 32,alpha=.85)
 if t or n==stats[0][0]:ax.annotate(n,(o,p),xytext=(-10,8),textcoords='offset points',fontsize=9)
ax.set(xlabel='Opposition   /   168 plans',ylabel='Palm-supported wrap   /   60 plans',title='90 variants + original   •   orange = tuning set',ylim=(-2,60));ax.grid(alpha=.16)
arr=np.array([next(r[5:11] for r in stats if r[0]==n) for n in hands])
bx.imshow(arr,cmap='GnBu',vmin=0,vmax=10)
for (i,j),v in np.ndenumerate(arr):bx.text(j,i,str(v),ha='center',va='center',color='white' if v>6 else '#133045')
bx.set_xticks(range(6),['30','50','70','30','50','70']);bx.set_yticks(range(4),hands);bx.axvline(2.5,color='white',lw=4);bx.set_title('Sphere               Cylinder\nPasses per 10 plans');bx.set_xlabel('Diameter (mm)')
fig.savefig(root/'final.png',dpi=150)

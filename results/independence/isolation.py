import numpy as np,csv,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
def ft(n):return FontProperties(fname='/System/Library/Fonts/STHeiti Medium.ttc',size=n)
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.065,right=.97,bottom=.18,top=.78,wspace=.24)
fig.text(.06,.91,'相邻指隔离   /   食指运动时，拇指最容易被带动',fontproperties=ft(19),color='#143353')
for n,c in zip(['H00','S072','S027','S095'],['#243756','#008676','#cc6518','#9361b7']):
 z=np.load(n+'_isolate.npz')['a'][:,25:28];v=np.linalg.norm(z[6680:7130]-z[6655:6680].mean(0),axis=1)
 a.plot(v,c=c,label=n+'  %.2f mm'%v.max(),lw=2)
a.axhline(3,ls='--',color='#ab5656');a.set_ylim(0,9.6);a.set_xlim(0,450);a.legend(ncol=2,frameon=False,fontsize=10)
a.set_xlabel('食指开始运动后的时间 (ms)',fontproperties=ft(11));a.set_title('保持半屈的拇指末节偏移 (mm)   /   虚线为 3 mm',fontproperties=ft(12))
a.spines[['right','top']].set_visible(False)
names=['thumb','index','middle','ring','little'];lbl=['拇','食','中','环','小'];d=list(csv.DictReader(open('events.csv')))
M=np.zeros((5,5))+np.nan
for i in range(5):
 for j in range(5):
  if abs(i-j)==1:M[i,j]=sum(int(r['passed']) for r in d if r['name']!='H00' and r['move']==names[i] and r['hold']==names[j])
cm=plt.get_cmap('YlGnBu').copy();cm.set_bad('#edf2f6');b.imshow(M,cmap=cm,vmin=0,vmax=90,aspect='auto')
for (i,j),v in np.ndenumerate(M):
 if np.isfinite(v):b.text(j,i,'%d / 90'%v,ha='center',va='center',color='white' if v>45 else '#142536')
b.set_xticks(range(5),lbl,fontproperties=ft(11));b.set_yticks(range(5),lbl,fontproperties=ft(11));b.set_xlabel('保持指',fontproperties=ft(11));b.set_ylabel('运动指',fontproperties=ft(11));b.set_title('各方向通过手数   /   灰色未测试',fontproperties=ft(12))
fig.savefig('isolation.png',dpi=160);fig.savefig('iso_small.png',dpi=64)

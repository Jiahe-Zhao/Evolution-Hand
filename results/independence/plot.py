import matplotlib as mpl
mpl.use('Agg')
import numpy as np,csv,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
def ft(s):return FontProperties(fname='/System/Library/Fonts/STHeiti Medium.ttc',size=s)
names=['H00','S072','S027','S095'];tasks=['single','async','isolate'];col=['#243756','#008676','#cc6518','#9361b7']
idx=np.array([[23,24],[2,3],[7,8],[12,13],[17,18]])
with open('motion.csv','w') as f:
 w=csv.writer(f);w.writerow(['task','name','ms']+[n+'_'+m for n in ['thumb','index','middle','ring','little'] for m in ['target_pct','actual_pct','flex1_deg','flex2_deg','x_mm','y_mm','z_mm']])
 fig,axes=plt.subplots(5,3,figsize=(16,10),sharex='col',sharey=True,gridspec_kw={'width_ratios':[1,1,1.65]})
 fig.subplots_adjust(left=.066,right=.98,top=.81,bottom=.105,hspace=.18,wspace=.09)
 for j,task in enumerate(tasks):
  for k,n in enumerate(names):
   z=np.load(n+'_'+task+'.npz');a=z['a'];u=z['u'];y=100*(a[:,idx]/[.85,1.]).mean(2);t=np.arange(len(a))/1000
   data=np.concatenate([u[:,:,None]*100,y[:,:,None],np.rad2deg(a[:,idx]),a[:,25:40].reshape(-1,5,3)],2).reshape(len(t),-1)
   for b,row in enumerate(data):w.writerow([task,n,b,*row.round(5)])
   for i in range(5):
    ax=axes[i,j]
    if k==0:
     ax.grid(alpha=.17);ax.set_ylim(-8,113);ax.set_xlim(0,t[-1]);ax.spines[['top','right']].set_visible(False)
     if not j:ax.set_ylabel(['拇指','食指','中指','无名指','小指'][i],fontproperties=ft(13))
     if i==0:ax.set_title(['单指屈伸','五指异步屈伸','相邻指隔离'][j],fontproperties=ft(15),pad=16)
     if i==4:ax.set_xlabel('时间 (s)',fontproperties=ft(11))
    ax.plot(t,y[:,i],color=col[k],label=n,lw=1.45,alpha=.85)
    if k==3:ax.plot(t,u[:,i]*100,'--',color='#a3a7a9',lw=1.1,label='Target')
 fig.text(.055,.935,'P2   /   五指运动轨迹     ·     实测屈曲幅度占目标满幅的百分比',fontproperties=ft(20),color='#143353')
 fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.973),ncol=5,frameon=False)
 fig.text(.055,.88,'灰色虚线为指令。隔离测试中，一指保持在 50%，相邻指完成一次屈伸。曲线重叠表示跟踪接近，指端空间偏移另行计算。',fontproperties=ft(13))
 fig.savefig('curves.png',dpi=160);fig.savefig('curves_small.png',dpi=62)

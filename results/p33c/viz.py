from common import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(sz):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',sz)
navy='#142c41';gray='#536b83';bg='#eff4f8';white='white';teal='#027d71';blue='#3165b0';amber='#ae4a15';line='#d9e4ed'
def txt(x,y,t,s=24,c=navy,a='lm'):d.text((x,y),str(t),font=font(s),fill=c,anchor=a)
def box(x,y,w,h):d.rounded_rectangle((x,y,x+w,y+h),18,white)
def start(title,desc):
 global im,d
 im=Image.new('RGB',(1570,1020),bg);d=ImageDraw.Draw(im)
 txt(51,62,title,43);txt(52,124,desc,25,gray)
labels=['四指','五指','六指']
def performance():
 a=read('comparison')
 z=[next(x for x in a if x['t']==j and x['metric']=='all9') for j in [4,5,6,0]]
 start('跨代档案与增加样本量   /   进化能否稳定胜过随机搜索？','每次每种结构独立盲测 128 例。九项全过要求先抓稳，再通过保持、承重和六项扰动测试。')
 box(40,164,1490,317)
 for x,s in zip([122,426,720,1022,1342],['结构','进化通过率','随机通过率','差值（百分点）','95% 区间']):txt(x,214,s,24,gray,'mm')
 for i,q in enumerate(z):
  y=270+i*54
  for x,s,c in zip([122,426,720,1022,1342],[(labels+['合并'])[i],f"{int(q['E'])/q['N']:.2%}",f"{int(q['R'])/q['N']:.2%}",f"{q['delta']:+.2f}",f"[{q['lo']:+.2f}, {q['hi']:+.2f}]"],[navy,teal,blue,navy,navy]):txt(x,y,s,26 if i<3 else 30,c,'mm')
 box(40,504,738,464);box(800,504,730,464)
 txt(72,550,'六次独立重复',30);txt(73,600,'表格为进化减随机的百分点差。',22,gray)
 for i,s in enumerate(labels+['三类平均']):txt(265+i*143,650,s,22,gray,'mm')
 for r in R:
  y=698+(r-1)*45;txt(82,y,f'重复 {r}',22,gray)
  for j,v in enumerate(z):
   diff=v['r'+str(r)];x=265+j*143
   d.rounded_rectangle((x-62,y-19,x+62,y+19),6,'#d8f1e9' if diff>0 else '#feecde' if diff<0 else bg)
   txt(x,y,f'{diff:+.2f}',21,teal if diff>0 else amber if diff<0 else gray,'mm')
 txt(832,550,'其他任务的配对差值',30)
 txt(832,600,'进化减随机，横线为六次重复均值的 95% 区间。',22,gray)
 sub=[q for q in a if q['t']==0 and q['metric'] in ('stable','load','push','twist')]
 span=max(5,np.ceil(max(abs(q[k]) for q in sub for k in ['lo','hi'])/5)*5)
 def X(u):return 1210+173*u/span
 for u in [-span,0,span]:
  x=X(u);d.line((x,686,x,938),gray if u==0 else line,2);txt(x,653,int(u),21,gray,'mm')
 for j,q in enumerate(sub):
  y=707+j*67;txt(833,y,['初抓稳','双倍载荷','四向推力','双向扭矩'][j],23)
  d.line((X(q['lo']),y,X(q['hi']),y),navy,4);x=X(q['delta']);d.ellipse((x-8,y-8,x+8,y+8),navy)
  txt(1490,y,f"{round(q['delta'],6)+0.:+.2f}",22,navy,'rm')
 im.save('blind.png')
def archive():
 z=read('lineage');a=read('reliability_summary');b=read('recalls')
 start('筛选能否复现？   /   评测样本与历史手型','每组预算保持 848 次初抓。初代 12 只，每代 2 只新手与 2 只历史手，6 代后复筛 3 只，盲测 1 只。')
 box(40,168,1490,325);box(40,515,1490,444)
 txt(75,215,'同一批候选，分别用 8 例和 16 例进行筛选',31)
 for x,s in zip([240,565,840,1090,1340],['评测指标','8 例','16 例','差值','95% 区间']):txt(x,273,s,22,gray,'mm')
 for j,q in enumerate(a):
  y=330+52*j
  for x,s,c in zip([240,565,840,1090,1340],[['两次选中同一手型','选中后留出集通过率','距留出集最佳的差距'][j],f"{q['short']:.1f}%",f"{q['long']:.1f}%",f"{q['delta']:+.2f}",f"[{q['lo']:+.2f}, {q['hi']:+.2f}]"],[navy,blue,teal,navy,navy]):txt(x,y,s,25,c,'mm')
 txt(76,565,'36 个盲测名额来自哪一代？（去重后 31 只）',30)
 for i,s in enumerate(['初代']+[f'第 {k} 代' for k in R]):txt(325+169*i,637,s,23,gray,'mm')
 for j,side in enumerate('ER'):
  y=711+74*j;c=[teal,blue][j];txt(79,y,['进化组','随机组'][j],26,c)
  for i in range(7):
   n=sum(q['side']==side and q['born']==i for q in z)
   x=325+169*i;d.rounded_rectangle((x-69,y-27,x+69,y+27),10,bg)
   if n:d.rounded_rectangle((x-69,y-27,x-69+138*n/18,y+27),7,['#b6e7da','#bad5f8'][j])
   txt(x,y,n,26,navy,'mm')
 txt(76,872,f"共 {len(b)} 次召回，{int(sum(q['leader'] for q in b))} 次随即成为累计第一。{sum(q['recalled']>0 for q in z)} 个名额来自曾被召回的手型，去重后 13 只。",24)
 txt(76,921,'用 48 例复筛数据分层抽取互不重叠的筛选集与留出集。差值单位为百分点，500 次拆分不增加独立重复数。',21,gray)
 im.save('archive.png')
if __name__=='__main__':
 if Path('reliability_summary.csv').exists():archive()
 if Path('comparison.csv').exists():performance()

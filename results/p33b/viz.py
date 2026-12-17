from evaluate import *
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
def chart():
 A=read('comparison');D=read('details');C=read('trend')
 start('等预算搜索   /   进化能提高独立测试通过率吗？','每种结构独立重复 6 次，每次盲测 128 个条件。主要指标为抓稳后九项全部通过，未抓稳计失败。')
 box(40,165,740,475);box(800,165,730,475)
 txt(72,212,'每次盲测的差值',30);txt(72,260,'进化减随机，正值表示进化通过更多（百分点）',21,gray)
 for j,s in enumerate(labels+['三类平均']):txt(269+j*140,315,s,23,navy,'mm')
 for r in R:
  y=360+46*(r-1);txt(78,y,f'重复 {r}',22,gray)
  for j,t in enumerate(T+[0]):
   v=next(a[f'r{r}'] for a in A if a['t']==t and a['metric']=='all9')
   x=269+j*140;c=teal if v>0 else amber if v<0 else gray
   d.rounded_rectangle((x-62,y-20,x+62,y+20),7,'#dcf3ee' if v>0 else '#faeade' if v<0 else bg)
   txt(x,y,f'{v:+.1f}',22,c,'mm')
 txt(834,212,'六次平均与 95% 区间',30);txt(834,260,'横线跨过零时，差值方向仍不确定。',21,gray)
 Z=[next(a for a in A if a['t']==t and a['metric']=='all9') for t in T+[0]]
 bound=max(10,np.ceil(max(abs(z[k]) for z in Z for k in ('lo','hi'))/5)*5)
 def scale(x):return 1180+198*x/bound
 for v in [-bound,0,bound]:
  x=scale(v);d.line((x,319,x,593),gray if v==0 else line,2);txt(x,302,f'{v:+.0f}',20,gray,'mm')
 for j,z in enumerate(Z):
  y=360+j*70;txt(834,y,(labels+['三类平均'])[j],23)
  c=blue if j<3 else navy
  d.line((scale(z['lo']),y,scale(z['hi']),y),c,4)
  x=scale(z['mean']);d.ellipse((x-9,y-9,x+9,y+9),c)
  txt(1494,y,f"{z['mean']:+.2f}",23,c,'rm')
 box(40,660,1490,325);txt(75,709,'训练阶段每代新增手型的九项全过率',28)
 txt(1130,708,'● 进化',23,teal);txt(1310,708,'● 随机',23,blue)
 for j in range(6):
  x=348+201*j;txt(x,758,f'第 {j+1} 代',22,gray,'mm')
  for i,s in enumerate(S):
   y=813+48*i;v=next(a['all9'] for a in C if a['side']==s and a['stage']==j+1)
   txt(x,y,f'{100*v:.1f}%',27,[teal,blue][i],'mm')
 txt(79,813,'进化后代',23,teal);txt(79,861,'随机新增',23,blue)
 txt(79,935,'每格来自 90 只新手型，各测 8 次。每代都换物体和位姿，适合横向比较同代两组。',23,gray)
 im.save('comparison.png')
def traits():
 A=read('features');B=read('factor');start('优秀手型有什么共同特征？','左侧在初代 540 只手中找关联，右侧在新物体上单独改动参数，检验能否提高九项全过率。')
 box(40,170,730,720);box(790,170,740,720)
 txt(75,222,'初代    /    前三分之一与其余手型之差',28)
 txt(75,277,'同一结构、同一重复内比较，随后等权汇总。',22,gray)
 for j,s in enumerate(labels):txt(374+j*145,337,s,23,gray,'mm')
 for i,(k,name) in enumerate(zip(K,['拇指长度','普通指长度','指根间距','指段半径','近节比例','基座 X 位移','拇指安装角','侧摆上限'])):
  y=392+i*60;txt(75,y,name,23)
  for j,t in enumerate(T):
   x=374+j*145;v=next(a['diff'] for a in A if a['stage']==0 and a['t']==t and a['parameter']==k)
   v=f'{100*v:+.1f}' if i<5 else f'{v:+.2f} mm' if i==5 else f'{v:+.1f}°'
   txt(x,y,v,22,teal if i in [3,5] else navy,'mm')
 txt(823,222,'配对实验    /    通过率变化（百分点）',28)
 txt(823,277,'同一背景下分别移动基座、缩小指段半径。',22,gray)
 for j,s in enumerate(['基座向腕部移 5 mm','指段半径减小 8%']):
  y=333+265*j;txt(823,y,s,25,teal)
  for k,t in enumerate(T+[0]):
   v=next(a for a in B if a['t']==t and a['parameter']==['mount_effect','radius_effect'][j] and a['metric']=='all9')
   yy=y+55+49*k;txt(835,yy,(labels+['三类平均'])[k],22);txt(1110,yy,f"{v['mean']:+.2f}",24,navy,'rm')
   txt(1475,yy,f"95% 区间  [{v['lo']:+.2f}, {v['hi']:+.2f}]",21,gray,'rm')
 txt(53,938,'左表前五项为缩放系数之差 × 100。右表每个效应对另一参数的两个水平取平均，6 组背景独立复测。',23,gray)
 im.save('traits.png')
if __name__=='__main__':
 if Path('factor.csv').exists():traits()
 if Path('comparison.csv').exists():chart()

from common import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(sz):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',sz)
navy='#182e45';gray='#4f677d';bg='#eff4f8';white='white';teal='#007866';blue='#29569d';amber='#a94b1a';line='#d9e4ed'
colors=['#68839a','#2a51a0','#c0671d',teal]
names=['A   固定随机','B   固定进化','C   自适应随机','D   自适应进化']
def txt(x,y,t,s=24,c=navy,a='lm'):d.text((x,y),str(t),font=font(s),fill=c,anchor=a)
def box(x,y,w,h):d.rounded_rectangle((x,y,x+w,y+h),18,white)
def start(title,desc):
 global im,d
 im=Image.new('RGB',(1480,955),bg);d=ImageDraw.Draw(im)
 txt(51,60,title,42);txt(52,119,desc,24,gray)
def curve():
 z=read('trend')
 start('P3.4    六代搜索中的表现与形态差异','每代计算新生手在共同前 8 个物体条件上的成绩。三种结构等权，取 10 次独立重复的均值。')
 for i,n in enumerate(names):txt(170+364*i,184,n,25,colors[i],'mm')
 for j,(m,name,f) in enumerate([('new9','新生手九项全过率',100),('diversity','累计候选的平均形态距离',1)]):
  x=35+j*716;box(x,230,693,595);txt(x+35,284,name,30)
  a=np.array([[np.mean([q[m] for q in z if q['k']==k and q['side']==s])*f for k in range(7)] for s in 'ABCD'])
  lo=a.min()-.13*np.ptp(a);hi=a.max()+.13*np.ptp(a)
  y=lambda u:740-(u-lo)/(hi-lo)*380
  for v in np.linspace(lo,hi,5):
   txt(x+93,y(v),f'{v:.1f}%' if not j else f'{v:.3f}',20,gray,'rm')
   d.line((x+106,y(v),x+650,y(v)),line,2)
  for k in range(7):txt(x+110+k*89,775,'初代' if not k else str(k),20,gray,'mm')
  for i,w in enumerate(a):
   pts=[(x+110+k*89,y(v)) for k,v in enumerate(w)];d.line(pts,colors[i],4)
   for u,v in pts:d.ellipse((u-5,v-5,u+5,v+5),colors[i])
 txt(48,873,'平均形态距离取八项参数按允许范围归一化后的两两均方根距离，越大代表形态分布越分散。',23,gray)
 txt(48,916,'曲线反映搜索过程。最终冠军使用独立盲测评价。',23,gray)
 im.save('trend.png')
def main():
 z=read('overall');q=read('comparison')[:4]
 start('P3.4    等预算独立盲测','每组 3,840 次抓取，含未抓稳案例。九项全过要求先抓稳，再通过保持、载荷、推力及扭矩测试。')
 box(40,168,1400,340)
 for x,label in zip([365,627,887,1148,1378],['四指','五指','六指','总体','通过次数']):txt(x,211,label,24,gray,'rm')
 for i,s in enumerate('ABCD'):
  y=275+i*62;txt(76,y,names[i],25,colors[i])
  for x,t in zip([365,627,887,1148],[4,5,6,0]):
   v=next(a for a in z if a['side']==s and a['t']==t)
   txt(x,y,f"{v['all9']:.2f}%",27,colors[i] if not t else navy,'rm')
  txt(1378,y,int(v['success']),25,gray,'rm')
 box(40,534,1400,341)
 txt(73,579,'配对差值与 95% 置信区间（百分点）',26)
 txt(1380,579,'胜 / 平 / 负',24,gray,'rm')
 scale=max(max(abs(a['lo']),abs(a['hi'])) for a in q)
 X=lambda v:770+230*v/scale
 d.line((770,618,770,855),gray,2)
 for i,v in enumerate(q):
  y=650+57*i;c=teal if v['delta']>0 else amber
  txt(75,y,['D−C   自适应下的进化收益','B−A   固定下的进化收益','D−B   进化组改用自适应','C−A   随机组改用自适应'][i],23)
  txt(493,y,f"{v['delta']:+.2f}",25,c,'rm')
  d.line((X(v['lo']),y,X(v['hi']),y),c,5);a=X(v['delta']);d.ellipse((a-8,y-8,a+8,y+8),c)
  txt(1125,y,f"[{v['lo']:+.2f}, {v['hi']:+.2f}]",22,gray,'mm')
  txt(1380,y,'%d / %d / %d'%(v['pos'],10-v['pos']-v['neg'],v['neg']),24,navy,'rm')
 txt(50,916,'每次重复先等权平均四、五、六指手的通过率，再按 10 次配对差估计区间。竖线表示差值为零。',23,gray)
 im.save('blind.png')
if __name__=='__main__':curve();main()

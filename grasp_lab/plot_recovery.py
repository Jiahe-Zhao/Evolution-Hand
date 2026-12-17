from check_recovery import *
from PIL import Image,ImageDraw,ImageFont
import os
colors=['#94b9fd','#ffc072','#bea1ff','#63e7bb']
im=Image.new('RGB',(1830,950),'#0c1623');d=ImageDraw.Draw(im)
def text(x,y,t,n=24,c='#e1ebf6',a='lm'):
 d.text((x,y),t,font=ImageFont.truetype(os.environ.get('CJK_FONT','/System/Library/Fonts/STHeiti Medium.ttc'),n),fill=c,anchor=a)
text(52,65,'H54   /   首抓失败后，哪种策略更容易恢复？',40)
for k,l in enumerate(labels):text(61+k*450,156,l,28,colors[k])
for j,title in enumerate(['首抓未全过后的恢复率','平均尝试次数','累计九项抗扰全过率']):
 x=35+j*603;d.rounded_rectangle((x,215,x+555,837),18,fill='#172538')
 text(x+28,267,title,30)
 lo,hi=[(0,50),(1,3.5),(30,70)][j]
 X=lambda t:x+84+432*t/4
 Y=lambda v:702-354*(v-lo)/(hi-lo)
 for v in np.linspace(lo,hi,6):
  d.line((X(0),Y(v),X(4),Y(v)),fill='#364559')
  text(x+70,Y(v),f'{v:.1f}' if j==1 else f'{v:.0f}%',19,'#b6c6d8','rm')
 for t in range(5):text(X(t),737,'首抓' if not t else f'{t+1} 次',20,'#b6c6d8','mm')
 for k,arm in enumerate(arms):
  valid=[s['attempts'] for s in arm if s['attempts']]
  fails=[a for a in valid if not a[0]['all9']]
  vs=[]
  for n in range(1,6):
   solved=sum(any(t['all9'] for t in a[:n]) for a in valid)
   vs.append([(solved-len(valid)+len(fails))*100/len(fails),np.mean([min(n,len(a)) for a in valid]),solved*100/96][j])
  pts=[(X(i),Y(v)) for i,v in enumerate(vs)]
  d.line(pts,fill=colors[k],width=4)
  for u,v in pts:d.ellipse((u-5,v-5,u+5,v+5),fill=colors[k])
  text(x+24+k*135,794,'CDEF'[k]+' '+(f'{vs[-1]:.2f}' if j==1 else f'{vs[-1]:.1f}%'),23,colors[k])
text(55,895,'横轴为允许的总尝试次数。恢复率按各组首抓未通过九项的有效石块计算，平均次数按 94 块计算，最终通过率按全部 96 块计算。',24,'#a8bed2')
im.save(H/'curves.png')

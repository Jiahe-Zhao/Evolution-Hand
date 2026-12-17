"""Render the audited hand-by-hand table and paired topology curves."""
import csv,math,os,json
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageFont,ImageDraw
D=Path('topology')
hands=list(csv.DictReader(open(D/'hands.csv')))
groups=list(csv.DictReader(open(D/'groups.csv')))
stats=json.load(open(D/'summary.json'))['overall']
bg='#0b1623'; fg='#ebf1fa';muted='#a6bad1';blue='#8ab9ff';mint='#5fdfb6';gold='#f4c078';pink='#ff957f'
@lru_cache(None)
def font(n):return ImageFont.truetype(os.getenv('CJK_FONT','/System/Library/Fonts/STHeiti Medium.ttc'),n)
def text(x,y,t,n=22,c=fg,anchor='lm'):
 draw.text((x,y),str(t),font=font(n),fill=c,anchor=anchor)
def centered(x,y,t,n=22,c=fg):text(x,y,t,n,c,'mm')
def pct(x):return f'{float(x):.1f}%'
def card(x,y,w,h,col='#162636'):draw.rounded_rectangle((x,y,x+w,y+h),radius=15,fill=col)
def table():
 text(51,55,'20 种手型  /  同一批 32 块石头',40)
 text(53,119,'Hfs 中 f 为总指数量（含拇指），s 为每根普通手指的节数。首抓动作在 E 和 F 中完全相同。',24,muted)
 cols=[110,240,412,626,808,1010,1183,1370,1537,1720]
 for x,label in zip(cols,['手型','自由度','首抓抓稳','E 恢复','F 恢复','E 全过','F 全过','新增','丢失','净变化']):
  centered(x,198,label,23,blue if label.startswith('E') else mint if label.startswith('F') else fg)
 for i,r in enumerate(hands):
  y=255+i*50+12*(i//4)
  if i%4==0:card(43,y-23,1760,197,'#142437' if i//4%2==0 else '#192b3d')
  centered(cols[0],y,r['hand'],24);centered(cols[1],y,r['dof'],22,muted)
  for k,x,col in zip(['first_pct','E_recovery_pct','F_recovery_pct','E_pct','F_pct'],cols[2:7],[gold,blue,mint,blue,mint]):
   v=float(r[k]);width=round(v*3.1)
   if width:draw.rounded_rectangle((x-76,y-17,x-76+min(154,width),y+17),6,fill={'#8ab9ff':'#2f5176','#5fdfb6':'#1d584d','#f4c078':'#554738'}[col])
   centered(x,y,pct(v),22,col if v else '#8299b2')
  for k,x in zip(('added','lost','net'),cols[7:]):
   v=int(r[k]);centered(x,y,(f'{v:+d}' if k=='net' and v else str(v)),23,muted if not v else pink if k=='lost' or v<0 else mint)
 text(54,1324,'E  原始分阶段控制      F  自适应恢复      /      新增、丢失和净变化按同一手型在同一石块上最终九项全过的数量计算。',23)
 text(54,1375,'恢复率分母为可执行且首抓未全过的石块。每手 32 块，最终通过率变化 3.125 个百分点对应 1 块。',23,muted)
def charts():
 text(55,55,'手指数量、指节数量与抓取表现',40)
 text(56,117,'上排按总指数量分组，平均四种指节配置。下排按普通手指节数分组，平均五种总指配置。',24,muted)
 for x,label,color in [(60,'共同首抓',gold),(442,'E   原始分阶段控制',blue),(926,'F   自适应恢复',mint)]:
  text(x,176,'●   '+label,25,color)
 for row,group in enumerate(('fingers','segments')):
  rs=[r for r in groups if r['group']==group]
  for col,(name,keys) in enumerate([('首抓抓稳率',['first_pct']),('失败后恢复率',['E_recovery_pct','F_recovery_pct']),('五次内九项全过率',['E_pct','F_pct'])]):
   x=40+588*col;y=226+row*442;card(x,y,565,420)
   text(x+30,y+42,name,27)
   top=max(10,math.ceil((max(float(r[k]) for k in keys for r in rs)+2)/5)*5)
   X=lambda i:x+92+i*410/(len(rs)-1)
   Y=lambda v:y+335-v/top*220
   for i in range(5):
    v=top*i/4;yy=Y(v)
    draw.line((x+78,yy,x+519,yy),fill='#34465b')
    text(x+67,yy,f'{v:g}%',17,muted,'rm')
   for i,r in enumerate(rs):centered(X(i),y+378,r['value']+(' 指' if not row else ' 节'),20,muted)
   for a,key in enumerate(keys):
    color=[blue,mint][a] if col else gold
    pts=[(X(i),Y(float(r[key]))) for i,r in enumerate(rs)]
    draw.line(pts,fill=color,width=4)
    for i,(xx,yy) in enumerate(pts):
     draw.ellipse((xx-6,yy-6,xx+6,yy+6),fill=color)
     other=float(rs[i][keys[1-a]]) if col else -1
     above=not col or float(rs[i][key])>other or (float(rs[i][key])==other and a)
     centered(xx,yy+(-22 if above else 21),pct(rs[i][key]),18,color)
 text(55,1138,'恢复率合并各组可执行的首抓失败样本计算。各点来自不同结构，连线用于比较相邻档位。',23,muted)
if __name__=='__main__':
 for fn,dim,draw_fn in [('hands.png',(1846,1430),table),('curves.png',(1820,1190),charts)]:
  im=Image.new('RGB',dim,bg);draw=ImageDraw.Draw(im);draw_fn();im.save(D/fn)

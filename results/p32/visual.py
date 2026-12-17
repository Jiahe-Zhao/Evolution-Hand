import style as f
from style import *
rows=read('summary32')
def row(t,k='all'):return next(a for a in rows if a['bank']=='main' and a['subset']==k and int(a['t'])==t)
im=Image.new('RGB',(1600,1060),'#f2f6fa');f.d=d=ImageDraw.Draw(im)
tx(55,58,'P3.2     抓得稳吗？用了哪些部位？',46)
tx(55,119,'四类物体  ·  每种手 800 次  ·  统一运动部件质量与总力矩上限  ·  同一预抓规划预算',26,grey)
for y,h in [(165,370),(557,272),(849,181)]:d.rounded_rectangle((42,y,1558,y+h),20,white)
tx(76,205,'任务能力',32,blue);tx(282,206,'每列均以 800 次为分母，初抓未稳计失败。单元格显示通过率和次数。',23,grey)
cols=[('stable','初抓稳住'),('load20','双倍重力载荷'),('push','四向推力全过'),('twist','正反扭矩全过'),('all9','九项全过')]
for j,(key,title) in enumerate(cols):
 x=240+j*255;tx(x+121,269,title,25,navy,'mm')
 for i,t in enumerate(ts):
  y=303+i*71
  if j==0:tx(86,y+28,names[i],29)
  a=int(row(t)[key]);d.rounded_rectangle((x,y,x+242,y+57),8,'#f0f4fa');d.rounded_rectangle((x,y,x+242*a/300,y+57),8,'#c5dcfa')
  tx(x+13,y+29,f'{a/8:.1f}%',27,navy);tx(x+221,y+29,a,22,grey,'rm')
tx(76,599,'实现方式',32,teal);tx(282,599,'仅统计抓稳案例，同一次可以同时有多个标签。',23,grey)
for j,(key,title) in enumerate([('palm','掌面承重'),('dual','双拇指对夹'),('wrap','多指包络')]):
 x=75+j*502;tx(x,656,title,24)
 for i,t in enumerate(ts):
  y=701+i*44;a=row(t)[key];n=int(row(t)['stable']);tx(x,y,names[i],21,grey)
  if a=='':
   tx(x+83,y,'不适用',21,grey);continue
  a=int(a);d.rounded_rectangle((x+70,y-7,x+290,y+7),7,'#e2eeed');d.rounded_rectangle((x+70,y-7,x+70+220*a/n,y+7),7,teal)
  tx(x+310,y,f'{a}/{n}  {a/n:.0%}',21)
tx(76,891,'三种手都抓稳的 100 个条件',28)
tx(76,947,'最大平移中位数',23,grey);tx(76,994,'绝对机械功中位数',23,grey)
for i,t in enumerate(ts):
 a=row(t,'common');x=653+i*330;tx(x,891,names[i],24,navy,'mm');tx(x,948,'%.2f mm'%float(a['slip']),26,teal,'mm');tx(x,996,'%.1f mJ'%float(a['total_mJ']),25,navy,'mm')
im.save('P32.png')

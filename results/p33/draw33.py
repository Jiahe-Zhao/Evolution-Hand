from style import *
import style as f
from PIL import ImageOps
colors=['#196f9b','#057961','#a64d16']
a=read('front')
g=a[1::6]
im=Image.new('RGB',(1560,990),'#102338');d=f.d=ImageDraw.Draw(im)
tx(52,62,'三种结构的进化后代与原始手',44,white)
tx(52,125,'同一缩放比例、同一腕部坐标、关节零位。青绿色为拇指，模型按复筛九项全过次数选取。',25,'#bbcedd')
for j,r in enumerate(g):
 x=40+500*j;t=j+4
 tx(x+235,200,names[j]+'     '+r['name'],30,white,'mm')
 for i,k in enumerate(['base','evo']):
  X=x+i*234
  pic=Image.open(k+str(t)+'.png').rotate(180).resize((234,234))
  im.paste(pic,(X,240));tx(X+117,510,['原始','后代'][i],24,['#bccada','#63e3c6'][i],'mm')
 for idx,(k,v) in enumerate(zip(['拇指长度','普通指长度','指根间距','指段半径','拇指基座位移','拇指安装角变化','侧摆上限'],['thumb','fingers','width','radius','mount_mm','angle_deg','lateral_deg'])):
  y=583+51*idx;tx(x+26,y,k,24,'#c4d8e9')
  txt=f"{(r[v]-1)*100:+.1f}%" if idx<4 else f"{r[v]:+.1f} mm" if idx==4 else f"{r[v]:+.1f}°" if idx==5 else f"±{r[v]:.1f}°"
  tx(x+423,y,txt,26,white,'rm')
tx(57,951,'百分比为生成参数相对基准的变化，六指两侧拇指同步变异。显示碰撞模型及掌缘外观。',21,'#a4bfdb')
im.save('hands.png')
im=Image.new('RGB',(1560,1040),'#f3f7fa');d=f.d=ImageDraw.Draw(im)
tx(52,64,'P3.3    抓稳、抗扰与机械功的权衡',43)
tx(53,124,'盲测 128 个条件  /  每种结构 6 只手  /  代表手在盲测前锁定',25,grey)
d.rounded_rectangle((40,174,1520,656),20,white)
tx(60,220,'九项全过次数',27);tx(79,268,'越高越好',21,grey)
xmin=int(min(r['work'] for r in a)//25)*25-25;xmax=int(max(r['work'] for r in a)//25)*25+25
ymax=(int(max(r['all9'] for r in a))//10+1)*10
def X(x):return 245+835*(x-xmin)/(xmax-xmin)
def Y(y):return 566-343*y/ymax
for i in range(0,ymax+1,10):
 d.line((245,Y(i),1080,Y(i)),fill='#dbe8f1',width=2);tx(221,Y(i),i,21,grey,'rm')
for i in range(xmin,xmax+1,50):tx(X(i),590,i,21,grey,'mm')
for r in a:
 x,y=X(r['work']),Y(r['all9']);c=colors[int(r['t'])-4]
 d.ellipse((x-10,y-10,x+10,y+10),c if r['pareto'] else white,c,3)
 if r['name']=='I_6_12':tx(x-66,y,'I_6_12',20,c,'mm')
 if r in g:d.rectangle((x-17,y-17,x+17,y+17),outline=c,width=2)
for i,c in enumerate(colors):tx(1150,248+i*48,'●   '+names[i],26,c)
for i,z in enumerate(['实心   四目标前沿','空心   被其他手支配','方框   进化代表']):tx(1150,423+45*i,z,22)
tx(660,631,'抓稳条件的机械功中位数（mJ）  ·  越低越好',21,grey,'mm')
tx(52,711,'锁定的进化代表',30);tx(390,711,'前沿还考虑抓稳次数和最大平移中位数，图中只画两个维度。',23,grey)
for x,z in zip([60,430,675,912,1165,1395],['手型','抓稳','九项全过','双倍载荷','机械功','最大平移']):tx(x,778,z,24,grey)
for j,r in enumerate(g):
 for x,z in zip([60,430,675,912,1165,1395],[names[j]+'  '+r['name'],int(r['stable']),int(r['all9']),int(r['load']),f"{r['work']:.0f} mJ",f"{r['slip']:.2f} mm"]):tx(x,842+69*j,z,26,colors[j])
im.save('pareto.png')

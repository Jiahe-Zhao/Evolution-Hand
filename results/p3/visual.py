from audit import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(s):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',s)
navy='#152b3f';teal='#007c6c';blue='#375eca';grey='#566e85';lite='#e2ebf1';orange='#ac4c15'
def tx(x,y,t,s=25,c=navy,a='lm'):d.text((x,y),str(t),font=font(s),fill=c,anchor=a)
def start(title,sub):
 global im,d
 im=Image.new('RGB',(1600,940),'#f4f7fa');d=ImageDraw.Draw(im)
 tx(60,47,'MORPHLAB     /     P3       ·       AX50 MINERAL V3',21,teal)
 tx(1540,48,'五指固定腕     /     第 1 轮',22,grey,'rm')
 tx(58,109,title,46);tx(61,166,sub,25,grey)
def save(n):
 im.save(n+'.png');im.resize((960,564)).save(n+'s.png')
if __name__=='__main__':
 a=read('progress');b=read('heldout')
 start('进化搜索找到了哪些优势？','相同的首代 64 只手，每组累计评估 1,280 个候选。左侧看搜索表现，右侧换新样例复测。')
 for x,w in [(50,825),(900,650)]:d.rounded_rectangle((x,213,x+w,838),22,fill='white')
 tx(90,270,'四项初筛指标的综合覆盖范围',31)
 tx(90,316,'超体积越大，找到的折中解覆盖范围越广',22,grey)
 for y in [.2,.3,.4,.5]:
  yy=738-1150*(y-.2);d.line((164,yy,760,yy),fill=lite,width=2);tx(145,yy,f'{y:.1f}',20,grey,'rm')
 for i in [1,5,10,15,20]:tx(169+(i-1)*30,770,i,20,grey,'mm')
 tx(790,770,'代',20,grey)
 for tag,t,c,yy in [('G','进化',teal,370),('R','随机',blue,370)]:
  tx(105 if tag=='G' else 295,yy,'●  '+t,22,c)
  z=[float(r['hv']) for r in a if r['tag']==tag]
  pts=[(169+i*30,738-1150*(v-.2)) for i,v in enumerate(z)]
  d.line(pts,fill=c,width=5)
  for x,y in pts:d.ellipse((x-4,y-4,x+4,y+4),fill=c)
  tx(750,pts[-1][1]+(-14 if tag=='G' else 14),f'{z[-1]:.3f}',23,c)
 tx(940,270,'各取 64 只手，换样例盲测',30)
 tx(940,315,'按每只手的通过比例取平均',22,grey)
 for i,(metric,label) in enumerate([('pinch','精捏'),('wrap','包络'),('ind','独立运动')]):
  y=390+i*143;tx(940,y,label,26)
  for j,(tag,t,c) in enumerate([('G','进化',teal),('R','随机',blue)]):
   rate=np.mean([float(r[metric]) for r in read(tag+'blind')]);yy=y+42+40*j
   tx(943,yy,t,21,c);d.rounded_rectangle((1015,yy-9,1395,yy+9),7,fill=lite);d.rounded_rectangle((1015,yy-9,1015+380*rate,yy+9),7,fill=c);tx(1500,yy,f'{100*rate:.1f}%',22,c,'rm')
 tx(60,890,'初筛同时优化精捏、包络、手指独立性和碰撞体积。盲测只评价三项运动能力。单轮结果还需用其他随机种子复验。',23,grey)
 save('search')
 start('换回原始模型，哪只手更全面？','同任务预算一致。每格是该项通过比例，深色更高。均值等权，仅用于描述这一组任务。')
 tags=['opp','pinch','wrap','load','inhand','ind','force','macro'];den=[168,48,54,24,180,3,3,1]
 for j,t in enumerate(['对指','精捏','包络','抗扰','往返','独立','控力','均值']):tx(408+143*j,235,t,24,navy,'mm')
 for i,r in enumerate(b):
  n=r['name'];y=283+44*i+(8 if i>=3 else 0)+(8 if i>=8 else 0)
  tx(68,y,n,23);tx(202,y,('原始手' if i==0 else 'P2 参照' if i==1 else '首代均衡' if i==2 else ('进化' if i<8 else '随机')+['均衡','紧凑','包络','精捏','复筛'][int(n[-1])]),20,grey)
  for j,(k,t) in enumerate(zip(tags,den)):
   v=float(r[k])/t;x=408+143*j
   color=tuple(int(a+(b-a)*v) for a,b in zip([234,242,245],[0,105,96]))
   d.rounded_rectangle((x-68,y-19,x+68,y+19),5,fill=color)
   tx(x,y,f'{100*v:.1f}',22,'white' if v>.58 else navy,'mm')
 tx(62,899,'单位为 %。各项分母依次为 168、48、54、24、180、3、3。往返包括未能进掌的候选，抗扰包括未能稳定抓住的物体。',22,grey)
 save('validation')

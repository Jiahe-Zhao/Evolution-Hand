from stats26 import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(s):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',s)
navy='#11293f';teal='#007c70';blue='#295ac4';grey='#536981';white='#ffffff'
def tx(x,y,t,s=25,c=navy,a='lm'):d.text((x,y),str(t),font=font(s),fill=c,anchor=a)
names=['四指','五指','六指']
if __name__=='__main__':
 S=read(['main200','topo200'],2603,200);O=sorted(json.load(open('2603.json')),key=key)
 im=Image.new('RGB',(1550,1000),'#f3f6fa');d=ImageDraw.Draw(im)
 tx(52,57,'同一批 800 个条件下，三种手能抓到哪一步？',42)
 tx(54,119,'P2.6  /  P3.1     固定腕   ·   等质量与总力矩上限   ·   每种条件只执行一次   ·   各列均以 800 为分母',25,grey)
 for j,(k,title,limit) in enumerate(zip(['valid','hold','ok'],['无碰撞起点','撤托 0.5 秒内位移 ≤ 10 mm','满足全部包络判据'],[800,320,16])):
  x=48+j*500;d.rounded_rectangle([x,166,x+477,519],20,white)
  tx(x+22,203,title,26);tx(x+450,244,f'满格 {limit} 次',19,grey,'rm')
  for a,t in enumerate([4,5,6]):
   y=291+82*a;tx(x+22,y,names[a],22)
   for b,m in enumerate('AB'):
    value=sum(r[k] for r in S[t,m,'equal']);yy=y-14+b*28
    d.rectangle((x+92,yy-6,x+370,yy+6),'#e9eff4');color=teal if b else '#94a7bd'
    if value:d.rectangle((x+92,yy-6,x+92+278*value/limit,yy+6),color)
    tx(x+443,yy,value,22,teal if b else grey,'rm')
 tx(58,557,'灰色为固定预抓姿态，绿色为按物体重新规划。下图仅统计重新规划后的位置保持率，未叠加指段和掌面受力要求。',23,grey)
 bins=[]
 for a,t in enumerate([4,5,6]):
  x=50+500*a;tx(x,622,names[a]+'    /    保持率',27)
  for z in range(4):
   tx(x+59,689+60*z,['+15','+7.5','0','−7.5'][z],18,grey,'rm')
   for j in range(4):
    b=[r for r,o in zip(S[t,'B','equal'],O) if int((o['x']+15)/7.5)==j and int((o['z']+15)/7.5)==3-z]
    p=sum(r['hold'] for r in b)/len(b);xx=x+69+j*96;yy=661+60*z
    bins.append(dict(t=t,xmin=-15+7.5*j,zmin=7.5-z*7.5,N=len(b),hold=sum(r['hold'] for r in b),ok=sum(r['ok'] for r in b)))
    color=tuple(np.round(np.array([222,238,242])*(1-p)+np.array([0,77,93])*p).astype(int))
    d.rectangle((xx,yy,xx+93,yy+57),color);tx(xx+46,yy+28,f'{p:.0%}',24,white if p>.5 else navy,'mm')
  for j,u in enumerate(['−15','−7.5','0','+7.5','+15']):tx(x+69+j*96,924,u,18,grey,'mm')
 tx(57,971,'横轴 X 向指尖，纵轴 Z 向小指，单位 mm。左侧刻度标出每行上界，最低 −15。每格混合四类物体及不同质量、摩擦和朝向。',21,grey)
 im.save('overview.png');wr('heat',bins)

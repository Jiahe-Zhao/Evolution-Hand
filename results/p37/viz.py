import csv
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(sz):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',sz)
navy='#182e45';gray='#4f677d';bg='#eff4f8';white='white';teal='#007866';blue='#29569d';amber='#a94b1a';line='#d9e4ed'
colors=['#68839a','#2a51a0',teal]
names=['A   随机搜索','B   当前进化','D   多样性进化']
def txt(x,y,t,s=24,c=navy,a='lm'):d.text((x,y),str(t),font=font(s),fill=c,anchor=a)
def box(x,y,w,h):d.rounded_rectangle((x,y,x+w,y+h),18,white)
def start(title,desc):
 global im,d
 im=Image.new('RGB',(1480,955),bg);d=ImageDraw.Draw(im)
 txt(51,60,title,42);txt(52,119,desc,24,gray)
def rows(n):return list(csv.DictReader(open(n+'.csv')))
z=rows('summary');s=rows('stability');p=rows('forecast')
start('P3.7    抓取成败与手型排名','左图按手型和物体条件拆分单次抓取结果的方差。右图比较同一批手在两套不同条件下的排名。')
box(36,165,710,690);box(766,165,678,690)
for j,(title,c) in enumerate(zip(['手型','物体条件','交互及残差'],[amber,blue,teal])):
 txt(225+j*185,224,title,23,c,'mm')
for i,v in enumerate(z[:5]):
 y=300+105*i;txt(64,y,['全部','池内','四指','五指','六指'][i],23)
 x=154
 for j,(k,c) in enumerate(zip('HOI',[amber,blue,teal])):
  num=float(v[k]);txt(225+185*j,y,f'{num:.2f}%',24,c,'mm')
  d.rectangle((x,y+25,x+num*5.54,y+45),c);x+=num*5.54
txt(806,222,'每只手的测试次数',24)
for j,a in enumerate(['次数','排名相关','前三重合','冠军相同']):txt(850+157*j,299,a,22,gray,'mm')
for i,v in enumerate(s):
 for j,t in enumerate([v['group']]+[format(float(v[k]),fmt) for k,fmt in [('rho','.3f'),('overlap','.1%'),('same','.1%')]]):txt(850+j*157,363+i*53,t,24,navy,'mm')
d.line((795,667,1414,667),line,2)
txt(800,715,'排名相关达到 0.8 的模型估算',25)
for j,v in enumerate(p[6:15:4]):txt(893+205*j,789,f"{'四五六'[j]}指 {int(float(v['n']))} 次",23,blue,'mm')
txt(44,908,'每池 24 只手，按四类物体均衡拆分 500 次。互不重叠的实测上限为每套 80 次，超过 80 次的估算有待验证。',22,gray)
im.save('results.png')

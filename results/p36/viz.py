from common import *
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
p=list(csv.DictReader(open('pools.csv')))
z=list(csv.DictReader(open('means.csv')))
q=list(csv.DictReader(open('comparison.csv')))
start('P3.6    原冠军经得起独立复验吗？','90 个候选池，每池 24 只手。每只用 160 个新条件重排，再用另 256 个条件确认入选方案。')
box(40,166,1400,334)
for x,label in zip([80,480,740,1000,1320],['搜索方式','原冠军','原三强重选','全部重选','全部重选增益']):txt(x,215,label,25,gray,'lm' if x==80 else 'rm')
for i,v in enumerate(z[:4]):
 y=276+i*61;txt(80,y,['总体',*names][i],26)
 for x,k in zip([480,740,1000,1320],['old','three','full','total']):
  a=float(v[k]);txt(x,y,f'{a:.2f}%' if k!='total' else f'{a:+.2f} 个百分点',26,navy if k!='total' else teal if a>=0 else amber,'rm')
box(40,522,665,352);box(725,522,715,352)
txt(72,569,'原冠军在 160 例重排中的位置',26)
for j,(a,b) in enumerate([(1,1),(2,3),(4,8),(9,16),(17,24)]):
 n=sum(a<=int(v['position'])<=b for v in p);y=624+j*48
 txt(73,y,str(a) if a==b else f'{a}–{b}',22)
 d.rectangle((180,y-10,180+n*8,y+10),fill=blue)
 txt(633,y,n,23,navy,'rm')
txt(760,569,'独立确认增益与 95% 区间（百分点）',26)
for j,v in enumerate(q[:3]):
 y=642+j*78;txt(760,y,['全部重选 − 原冠军','三强重选 − 原冠军','全部重选 − 三强重选'][j],23)
 txt(1390,y,'%+.2f   [%+.2f, %+.2f]'%tuple(float(v[k]) for k in ['delta','lo','hi']),24,blue,'rm')
txt(49,920,'每次重复先等权平均九个候选池，再按 10 次独立重复估计区间。左侧排名含同分决胜规则。',23,gray)
im.save('audit.png')

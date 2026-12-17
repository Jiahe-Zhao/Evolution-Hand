from PIL import Image,ImageDraw,ImageFont
import csv
a=list(csv.DictReader(open('summary.csv')))
im=Image.new('RGB',(1580,1030),'#eef3f6');d=ImageDraw.Draw(im)
def text(x,y,t,n=24,c='#153148',anchor='mm'):
 d.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n),fill=c,anchor=anchor)
text(48,60,'P4.2    同一只手，换控制方式能提高多少？',42,anchor='lm')
text(48,123,'每格 600 个条件，数字为通过率（%）。列为手指数，行为普通指节数。所有手使用相同的物体条件。',25,anchor='lm')
for j,m in enumerate(['hold','all9']):
 text(46,181+j*403,['撤托后抓稳 0.5 秒','抓稳后九项抗扰全过'][j],30,anchor='lm')
 M=max(int(v[m])/600 for v in a if v['group'].startswith('H'))
 for c in range(1,4):
  x=46+(c-1)*506;y=218+j*403
  d.rounded_rectangle((x,y,x+477,y+326),18,'white')
  text(x+238,y+34,['C1   统一闭合','C2   优化预抓','C3   优化预抓＋力反馈'][c-1],25)
  for f in range(2,7):
   X=x+104+(f-2)*81;text(X,y+85,str(f)+' 指',20)
   for s in range(1,5):
    Y=y+132+(s-1)*52
    if f==2:text(x+32,Y,str(s)+' 节',18)
    v=next(v for v in a if v['group']==f'H{f}{s}' and int(v['mode'])==c)
    p=int(v[m])/600;w=p/M
    d.rounded_rectangle((X-39,Y-24,X+39,Y+24),6,tuple(round(u*(1-w)+b*w) for u,b in zip((232,242,245),(4,98,97))))
    text(X,Y,f'{100*p:.1f}',22,'white' if w>.55 else '#153148')
text(48,990,'两行按各自行内最大值着色。分母包含初始化失败及未抓稳的案例。',22,anchor='lm')
im.save('compare.png')

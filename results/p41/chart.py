import csv
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(1260,700),'#f2f6f9');d=ImageDraw.Draw(im)
def text(x,y,t,n=26,col='#19394a',anchor='mm'):
 d.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n),fill=col,anchor=anchor)
text(48,55,'P4.1   /   随机关节姿态下的自碰撞',38,anchor='lm')
text(48,116,'每种手抽取 4,096 个姿态。格中数字为至少一对碰撞体重叠超过 0.8 mm 的比例。',25,anchor='lm')
for f in range(2,7):text(279+(f-2)*201,185,f'{f} 指')
for s in range(1,5):text(100,264+(s-1)*90,f'{s} 节')
for v in csv.DictReader(open('results/p41/stress.csv')):
 f,s=map(int,v['name'][1:]);x=279+(f-2)*201;y=264+(s-1)*90;p=int(v['over08'])/4096
 w=(p-.2)/.4
 d.rounded_rectangle((x-97,y-42,x+97,y+42),8,tuple(int(a*(1-w)+b*w) for a,b in zip((217,239,235),(8,84,103))))
 text(x,y,f'{100*p:.1f}%',31,'white' if p>.4 else '#0f3746')
text(48,625,'手指独立随机转动，未进行避碰规划。数值衡量姿态采样难度，不能当作抓取失败率。',24,anchor='lm')
im.save('stress.png')

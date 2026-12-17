from PIL import Image,ImageFont,ImageDraw
import csv
im=Image.new('RGB',(1580,1220),'#eef4f7');d=ImageDraw.Draw(im)
def txt(x,y,t,n=25,c='#10374b',a='mm'):
 d.text((x,y),str(t),font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n),fill=c,anchor=a)
names=['B192','B384','archive','screen','guard','both']
labels=['192 条原排序','384 条原排序','192 条仅重排历次优选','192 条分组动态筛选','192 条保守替换','分组筛选加入 384 优选']
def read(p):
 return {(v['group'],v['method']):v for v in csv.DictReader(open(p+'summary.csv'))}
R=read('');C=read('confirm_')
txt(44,55,'P4.2D    增加路径，还是改进姿态筛选？',43,a='lm')
txt(44,116,'主试验共 1,800 例。追加复验使用 600 个新手型与物体组合。两组均使用同样的 6 种手型。',26,a='lm')
d.rounded_rectangle((36,163,1544,674),21,'white')
for x,t in [(228,'选姿方法'),(594,'主试验抓稳率'),(988,'主试验九项全过率'),(1370,'复验九项全过率')]:txt(x,214,t,27)
colors=['#7990a0','#bd682d','#7990a0','#006c68','#27569e','#006c68']
for i,j in enumerate(names):
 y=282+65*i
 txt(66,y,labels[i],25,a='lm')
 for x,r,m,scale in [(411,R,'hold',.28),(805,R,'pass9',.105),(1192,C,'pass9',.15)]:
  v=r['all',j];rate=int(v[m])/int(v['N'])
  d.rounded_rectangle((x,y-12,x+min(241,225*rate/scale),y+12),5,colors[i])
  txt(x+320,y,'%.2f%%'%(100*rate),24,a='rm')
d.rounded_rectangle((36,700,1544,1116),21,'white')
txt(70,750,'主试验各手型九项全过数    /    每种 300 例',30,a='lm')
for i,j in enumerate(['B192','B384','screen','guard']):
 y=876+i*60;txt(66,y,labels[names.index(j)],25,a='lm')
 for l,h in enumerate(['H21','H32','H44','H54','H63','H64']):
  x=508+l*170
  if i==0:txt(x,818,h,24)
  v=int(R[h,j]['pass9']);u=v/45
  d.rounded_rectangle((x-78,y-27,x+78,y+27),6,tuple(round(255+(c-255)*u) for c in (0,106,101)))
  txt(x,y,v,25,'white' if u>.55 else '#123545')
txt(48,1166,'保守替换仅在原姿态预演已失败时启用备选。分组筛选对全部候选重新排序。复验与主试验的物体条件不同。',24,a='lm')
im.save('comparison.png')

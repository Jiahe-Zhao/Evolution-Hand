from PIL import Image,ImageDraw,ImageFont
import csv
rows=list(csv.DictReader(open('paired.csv')))
R={(r['group'],r['metric'],int(r['start']),int(r['end'])):r for r in rows if r['system']=='joint'}
def values(g,m='all9'):
 a=R[g,m,12,192];b=R[g,m,48,192]
 return [int(a['before']),int(b['before']),int(a['after'])]
def canvas(w,h):
 global im,d
 im=Image.new('RGB',(w,h),'#f0f5f8');d=ImageDraw.Draw(im)
def txt(x,y,t,n=25,c='#10374b',a='mm'):
 d.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n),fill=c,anchor=a)
canvas(1500,1430)
txt(50,56,'P4.2C    哪些手型从更多预抓路径中获益？',42,a='lm')
txt(50,119,'每种手型 600 个相同条件。H63 表示共 6 指，每根普通指 3 节。拇指结构固定。',27,a='lm')
for x,t in [(117,'手型'),(450,'撤托后保持率  %'),(936,'九项全过率  %'),(1313,'全过率变化')]:
 txt(x,190,t,29)
for i,x in enumerate([287,450,613,773,936,1099,1258,1398]):
 txt(x,240,['12 条','48 条','192 条'] [i%3] if i<6 else ['12→192','48→192'][i-6],23)
for i in range(20):
 h='H%d%d'%(2+i//4,i%4+1);y=291+51*i+8*(i//4)
 txt(117,y,h,26)
 a,b=values(h,'hold'),values(h)
 for x,v,scale in zip([287,450,613,773,936,1099,1258,1398],a+b+[b[2]-b[0],b[2]-b[1]],[200]*3+[100]*3+[40]*2):
  u=v/scale;color=(25,93,151) if x<700 else (0,110,101) if x<1200 else (173,71,24)
  d.rounded_rectangle((x- (68 if x>1200 else 79),y-24,x+(68 if x>1200 else 79),y+24),6,tuple(round(255+(c-255)*u) for c in color))
  txt(x,y,('%+.2f' if x>1200 else '%.2f')%(v/6),25,'white' if u>.63 else '#10374b')
txt(50,1380,'右侧两列单位为百分点。颜色越深数值越大，保持率、全过率、增幅分别使用独立色阶。',24,a='lm')
im.save('matrix.png')
canvas(1560,1020)
txt(46,57,'增加路径后，多指手多通过了多少？',42,a='lm')
txt(46,122,'左图看通过率增加了多少个百分点，右图看 12 条相对 192 条少了多少比例。横线为配对 95% 区间。',26,a='lm')
for j,(title,lo,hi) in enumerate([('九项全过率增幅   /   百分点',0,6.5),('相对缺口   /   %',0,80)]):
 x=40+j*750;d.rounded_rectangle((x,170,x+725,879),20,'white')
 txt(x+363,218,title,30)
 for t in ([0,2,4,6] if j==0 else [0,20,40,60,80]):
  p=x+120+t*478/hi
  d.line((p,283,p,851),'#dfe9ec',2);txt(p,264,str(t),21)
 for i,g in enumerate(['F2','F3','F4','F5','F6','S1','S2','S3','S4']):
  y=319+i*62+int(i>=5)*26
  r=R[g,'all9',12,192] if not j else next(r for r in csv.DictReader(open('relative.csv')) if r['group']==g and r['start']=='12')
  v,l,h=[float(r[k]) for k in ('relative_gap_pct' if j else 'pp','low','high')]
  c='#00796e' if i<5 else '#2a60a0'
  txt(x+60,y,g[1]+(' 指' if i<5 else ' 节'),26,c)
  p,q,z=[x+120+t*478/hi for t in (v,l,h)]
  d.line((q,y,z,y),c,4);d.ellipse((p-9,y-9,p+9,y+9),c)
  txt(x+670,y,('%.1f%%' if j else '+%.2f')%v,25,c)
txt(51,944,'同一批手型按指数组和普通指节数组分别汇总。相对缺口 = 1 − 12 条通过数 / 192 条通过数。',26,a='lm')
im.save('dependence.png')

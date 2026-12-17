"""Plot first hold and eventual nine-branch success counts with a shared scale."""
from pathlib import Path
import csv,os
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
D=Path('structure')
data={r['key']:r for r in csv.DictReader(open(D/'summary.csv'))}
cols=[
('01   力矩分配','普通指屈曲轴上限（N·m）',[
('H64','六指原版'),('six_match','六指提高总上限'),('six_shift','六指侧摆让给屈曲'),('H54','五指原版'),('five_low','五指降低总上限')]),
('02   屈曲与联动','普通指累计上限（rad）',[
('H52','二节'),('three_short','三节限幅'),('four_short','四节限幅'),('four_short_link','四节限幅联动'),('H53','三节原版'),('H54','四节原版'),('four_link','四节联动'),('link_sync','联动＋同步指令'),('free_sync','仅同步指令')]),
('03   拇指根安装','相对五指四节原版，逐项改变',[
('H54','原版'),('dx-','向掌根 5 mm'),('dx+','向指根 5 mm'),('dz-','向掌外 4 mm'),('dz+','向四指 4 mm'),('ry-','绕 Y 轴 −7.5°'),('ry+','绕 Y 轴 +7.5°'),('rz-','绕 Z 轴 −7.5°'),('rz+','绕 Z 轴 +7.5°')])]
im=Image.new('RGB',(1960,1240),'#0b1623');d=ImageDraw.Draw(im)
@lru_cache(None)
def font(n):return ImageFont.truetype(os.getenv('CJK_FONT','/System/Library/Fonts/STHeiti Medium.ttc'),n)
def text(x,y,v,n=23,c='#e6f0fa',anchor='lm'):d.text((x,y),str(v),font=font(n),fill=c,anchor=anchor)
muted='#a3bad3';blue='#8cbaff';green='#6ce1b9'
text(49,65,'结构消融   /   每项使用相同的 32 块石头',41)
text(54,131,'固定 E 控制器    ·    每次 12 个候选、2 次预演    ·    穿透 ≤ 0.8 mm',26,muted)
text(1110,130,'●   首抓抓稳数',27,blue);text(1455,130,'●   五次内九项全过数',27,green)
maxv=max(int(a[k]) for a in data.values()for k in ('first','strict'))
for col,(title,caption,rows) in enumerate(cols):
 x=38+638*col
 d.rounded_rectangle((x,195,x+608,1129),22,fill='#172637')
 text(x+22,243,title,32);text(x+23,293,caption,22,muted)
 for j,(key,label) in enumerate(rows):
  r=data[key];y=364+j*88
  if key in ['H54','H64']:d.rounded_rectangle((x+9,y-37,x+599,y+37),12,fill='#20364e')
  text(x+21,y,label,21)
  if col<2:text(x+282,y,f"{float(r['flex_cap']):.3f}" if not col else r['arc'],20,muted,'rm')
  for offset,k,c in [(-15,'first',blue),(15,'strict',green)]:
   n=int(r[k]);a=x+(302 if col<2 else 220);b=a+int(n*(x+543-a)/maxv)
   d.rounded_rectangle((a,y+offset-8,b,y+offset+8),4,fill=c)
   text(b+11,y+offset,n,20,c)
text(52,1186,'蓝、绿为独立指标。首抓抓稳无需通过扰动；后续重试也可能全过。每多通过 1 块，对应 3.125 个百分点。',24,muted)
im.save(D/'comparison.png')

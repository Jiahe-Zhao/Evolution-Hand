from PIL import Image,ImageDraw,ImageFont
import csv
def get(f):return list(csv.DictReader(open(f+'.csv')))
a=get('feedback');b=get('two_summary')
im=Image.new('RGB',(1550,1110),'#edf3f7');d=ImageDraw.Draw(im)
def txt(x,y,t,size=26,col='#14364b',anchor='mm'):
 d.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size),fill=col,anchor=anchor)
txt(48,60,'P4.2B    增加预抓路径，能否提高抓握成功率？',42,anchor='lm')
txt(49,120,'上排固定控制方法，每档 12,000 例。下排对比 192 条路径下的力反馈，仅使用第 2、3 轮，每组 8,000 例。',24,anchor='lm')
for j,(title,m) in enumerate([('静态平衡','static'),('撤托后保持','stable'),('九项全过','pass9')]):
 x=40+j*498
 d.rounded_rectangle((x,170,x+476,509),20,'white');txt(x+238,221,title,30)
 q=[v for v in a if v['group']=='all' and v['mode']=='2']
 for i,v in enumerate(q):
  y=302+i*76;txt(x+56,y,v['budget'],24)
  w=int(v[m])/max(int(z[m]) for z in q)
  d.rounded_rectangle((x+104,y-15,x+104+233*w,y+15),6,('#8ea7bc','#4374af','#007c75')[i])
  txt(x+455,y,'%.2f%%'%(int(v[m])/120),24,anchor='rm')
d.rounded_rectangle((40,536,1510,891),20,'white')
for x,t in zip([258,605,840,1090,1350],['反馈规则','撤托保持','九项全过','重叠超限 ↓','位移超限 ↓']):txt(x,587,t,25,'#526c7c')
for i,v in enumerate([v for v in a if v['group']=='confirm' and v['budget']=='192']):
 y=649+i*63
 txt(258,y,['无反馈','原反馈','限力与滤波','接近超限时减力'][i],26)
 for x,m in zip([605,840,1090,1350],['stable','pass9','depth','slip']):txt(x,y,'%.2f%%'%(int(v[m])/80),26)
d.rounded_rectangle((40,916,1510,1064),20,'#11364b')
txt(76,962,'两指静态修正   /   修正前每档均为 0 解',27,'white','lm')
for i,v in enumerate([q for q in b if q['c']=='2']):
 txt(290+470*i,1021,'%s 条路径    %s / 2400 找到解'%(v['n'],v['repaired']),24,'#90e1d3')
im.save('compare.png')
im=Image.new('RGB',(1460,770),'#eef4f8');d=ImageDraw.Draw(im)
txt(45,56,'P4.2B    两指静态修正与新反馈合用',40,anchor='lm')
txt(45,114,'每档 20 种手 × 600 个物体条件。左图只看两指手的 2,400 例。右图包含全部 12,000 例。',23,anchor='lm')
for j,g in enumerate(['F2','all']):
 x=40+j*702
 d.rounded_rectangle((x,163,x+675,679),20,'white')
 txt(x+337,218,['两指手','全部手型'][j],31)
 for i,label in enumerate(['静态可行','撤托保持','九项全过']):
  y=309+i*140;txt(x+105,y+34,label,24)
  for l,v in enumerate([q for q in get('combined') if q['group']==g]):
   z=int(v[['static','stable','pass9'][i]])/int(v['n']);yy=y+34*l
   txt(x+232,yy,v['budget'],21)
   d.rectangle((x+272,yy-11,x+272+260*z/([.15,.11,.02] if not j else [.5,.20,.07])[i],yy+11),['#90adbc','#4374af','#007c75'][l])
   txt(x+642,yy,'%.2f%%'%(100*z),21,anchor='rm')
txt(45,728,'每项从上至下分别搜索 12、48、192 条路径。各项横条按不同量程绘制，请在同一项内比较。',23,anchor='lm')
im.save('joint.png')

import visual as a
from visual import Image,ImageDraw,tx,read,navy
import cv2,subprocess,numpy as np
p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r','25','-i','-','-an','-pix_fmt','yuv420p','-movflags','+faststart','-c:v','libx264','-preset','veryfast','-crf','17','P3.mp4'],stdin=subprocess.PIPE)
ns=['H00','S034','P3G0','P3R0']
green='#72e0c8';white='#eef5fc';gray='#abbdd1'
for idx,h in enumerate(['neutral','sphere','cylinder']):
 if idx:
  c=cv2.VideoCapture(h+'.mp4')
  rows=[r for r in read('clips') if r['shape']==h]
  assert [r['name'] for r in rows]==ns
 for i in range(175 if idx else 90):
  im=Image.new('RGB',(1600,900),'#102138');a.d=ImageDraw.Draw(im)
  tx(60,52,'MORPHLAB    /    P3     ·     01     /     五指形态搜索',26,green)
  tx(1534,52,'固定腕   /   MuJoCo   /   原始模型复验',23,gray,'rm')
  tx(58,124,['同一比例下的四只手','50 mm 球体包络','50 mm 圆柱包络'][idx],47,white)
  if idx:
   ms=min(1200,8*(i+1));tx(1534,124,('有托支撑' if ms<=700 else '撤托保持')+f'     {ms} ms',30,white,'rm')
   if i<150:
    ok,arr=c.read();assert ok
   im.paste(Image.fromarray(arr[:,:,::-1]),(0,245))
  for j,n in enumerate(ns):
   x=200+j*400;tx(x,207,n+'   '+['原始手','P2 参照','进化均衡','随机均衡'][j],28,white,'mm')
   if not idx:
    im.paste(Image.open(n+'.png').resize((400,400)),(j*400,245))
    o=next(r for r in read('heldout') if r['name']==n)
    tx(x,709,'七项均值   %.1f%%'%(100*float(o['macro'])),27,green,'mm')
   else:
    r=rows[j]
    tx(x,705,('通过' if int(r['passed']) else '未通过 · 有效手指数不足') if ms==1200 else '接触求解中',26,green if ms==1200 and int(r['passed']) else white,'mm')
  if idx:
   a.d.rectangle((60,762,1540,770),fill='#536379');a.d.rectangle((60,762,60+1480*ms/1200,770),fill=green)
   tx(800,831,'同一物体、摆位与闭合方案    /    700 ms 撤托    /    5 倍慢放    /    选例仅展示动作',24,gray,'mm')
  else:tx(800,822,'青色为拇指。均衡手按初筛三项运动能力选取，七项均值来自后续独立复验。',25,gray,'mm')
  p.stdin.write(im.tobytes())
  if idx==0 and i==0:im.save('hands.png')
for n in ['search','validation']:
 im=Image.open(n+'.png').resize((1532,900));z=Image.new('RGB',(1600,900),'#f4f7fa');z.paste(im,(34,0))
 for _ in range(125):p.stdin.write(z.tobytes())
p.stdin.close();assert p.wait()==0
c=cv2.VideoCapture('P3.mp4');v=[];i=0
while True:
 ok,arr=c.read()
 if not ok:break
 if i in [2,176,251,323,434,470,614,688]:v.append(cv2.resize(arr,(432,243)))
 i+=1
assert i==690
cv2.imwrite('qa.jpg',np.vstack([np.hstack(v[j:j+2]) for j in range(0,8,2)]))

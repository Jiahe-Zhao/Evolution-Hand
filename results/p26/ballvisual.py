import fig as f,cv2,subprocess
from fig import *
a,b=[np.loadtxt('ball_'+k+'.csv',skiprows=1,delimiter=',') for k in ('old','under')]
p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x840','-r','25','-i','-','-an','-pix_fmt','yuv420p','-movflags','+faststart','-c:v','libx264','-preset','veryfast','-crf','16','ball.mp4'],stdin=subprocess.PIPE)
cap=cv2.VideoCapture('ball_raw.mp4');mint='#64ebc7';gold='#ffc57e';light='#c1d1e4'
for i in range(285):
 ms=min(1200,5*(i+1))
 if i<240:
  ok,frame=cap.read();assert ok
 im=Image.new('RGB',(1280,840),'#102337');f.d=ImageDraw.Draw(im)
 tx(28,35,'T6   /   球体 #89     116.46 g    ·    直径 46.30 mm    ·    摩擦系数 0.571',23,light)
 tx(1252,35,('外部支撑' if ms<=700 else '撤托后')+f'   {ms if ms<=700 else ms-700} ms',25,white,'rm')
 im.paste(Image.fromarray(frame[:,:,::-1]),(0,124));f.d.line((640,125,640,642),'#305174',2)
 for j,h in enumerate([a,b]):
  x=320+640*j;k=min(len(h),ms)
  tx(x,88,['原动作    上侧先压','调整后    下侧先托'][j],32,[gold,mint][j],'mm')
  tx(x,682,f'下拇指  {h[k-1,6]:+.2f} N     上拇指  {h[k-1,7]:+.2f} N',25,white,'mm')
  label='滑移超限，定格在 85 ms' if j==0 and ms>=785 else '完整通过' if ms==1200 else '保持中' if ms>700 else '预抓闭合'
  tx(x,733,label+(f'    {h[700:k,16].max():.2f} mm' if k>700 else ''),24,[gold,mint][j],'mm')
 tx(640,798,'白十字为球心，绿点为下拇指接触投影   ·   竖直力向上为正   ·   数值为撤托后最大位移   ·   0.125 倍速',20,light,'mm')
 if i==139:im.save('ball.png')
 p.stdin.write(im.tobytes())
p.stdin.close();assert p.wait()==0
im=Image.new('RGB',(1350,790),'#f4f8fb');f.d=ImageDraw.Draw(im)
tx(50,50,'球体 #89   /   撤托前后两根拇指对球的竖直力',36)
tx(50,106,'向上为正。曲线为每 5 ms 均值，竖线位置为撤托时刻，原动作在撤托后 85 ms 停止。',23,grey)
for j,h in enumerate([a,b]):
 x=90+660*j
 tx(x,177,['原动作','下方拇指先托'][j],29)
 for v in range(-4,7,2):
  y=463-v*39;f.d.line((x,y,x+544,y),'#c7d6e0' if v else '#728899',2);tx(x-12,y,str(v),18,grey,'rm')
 f.d.line((x+136,217,x+136,622),grey,2)
 for k,color in [(6,teal),(7,blue)]:
  vals=h[500:,k].reshape(-1,5).mean(axis=1)
  f.d.line([(x+(i+.5)*544/140,463-39*float(v)) for i,v in enumerate(vals)],color,4)
 for dt in [-200,0,200,400,500]:tx(x+(dt+200)*544/700,650,str(dt),19,grey,'mm')
tx(75,720,'下拇指  /  N',24,teal);tx(298,720,'镜像拇指  /  N',24,blue);tx(1270,720,'相对撤托时刻  /  ms',22,grey,'rm')
im.save('ball_force.png')

import fig as f,cv2,subprocess
from fig import *
p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1360x760','-r','25','-i','-','-an','-pix_fmt','yuv420p','-movflags','+faststart','-c:v','libx264','-preset','veryfast','-crf','16','compare.mp4'],stdin=subprocess.PIPE)
obj=json.load(open('2603.json'));mint='#71e4c0';gold='#ffb568';light='#ccd9e8'
for j,h in enumerate(hs):
 rows=[r for r in load('clips') if r['shape']==h];cap=cv2.VideoCapture(h+'.mp4');o=next(o for o in obj if o['shape']==h and o['i']==int(rows[0]['i']))
 for b in range(134):
  if b<100:
   ok,frame=cap.read();assert ok
  im=Image.new('RGB',(1360,760),'#0f2035');f.d=ImageDraw.Draw(im);ms=min(1200,(b+1)*12)
  tx(32,40,'MORPHLAB    /    P3.1     同条件复跑     ·     代表性案例，按通过数优先选取',22,mint)
  tx(1320,40,'MuJoCo    /    0.3 倍速    /    末帧停留',21,light,'rm')
  tx(32,100,['球体','圆柱','长方体','不规则石块'][j]+f'   #{o["i"]}     {o["mass"]:.0f} g     μ = {o["mu"]:.2f}',33,white)
  tx(1320,100,('预置支撑' if ms<=700 else '撤托后')+f'   {ms if ms<=700 else ms-700} ms',30,gold if ms>700 else white,'rm')
  im.paste(Image.fromarray(frame[:,:,::-1]),(32,188))
  for a,r in enumerate(rows):
   x=248+432*a;tx(x,160,['四指   ·   1 + 3','五指   ·   1 + 4','六指   ·   2 + 4'][a],25,white,'mm')
   end=int(r['free_ms'])+700
   if ms>=end:
    tx(x,658,{'ok':'通过','drop':'滑落，画面冻结','digits':'普通指受力不足','palm':'掌面压力不足'}[r['reason']],26,mint if r['ok']=='1' else gold,'mm')
    tx(x,710,f"最大位移  {float(r['slip']):.2f} mm",23,white,'mm')
   else:tx(x,680,'闭合与稳定' if ms<=700 else '保持中',25,light,'mm')
  p.stdin.write(im.tobytes())
 cap.release()
p.stdin.close();assert p.wait()==0

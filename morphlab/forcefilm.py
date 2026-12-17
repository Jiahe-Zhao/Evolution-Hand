import os
os.environ['MUJOCO_GL']='egl'
from morphlab.forcep2 import *
from PIL import Image,ImageDraw,ImageFont
import matplotlib.font_manager as fm,subprocess
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
rows=read(out/'pilot_valid.csv')
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1520x720','-r','24','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(out/'sync.mp4')],stdin=subprocess.PIPE)
for t,title in zip(tasks,['Fragile sphere  /  total limit 1.5 N','Moving plate  /  target 0.5 N','Variable load  /  +0.18 to +0.35 N']):
 views=[];press=t=='press'
 for n in pilot:
  r=next(r for r in rows if r['name']==n and r['task']==t);m,ini,*_=startpose(n,t,int(r['profile'])//(4 if press else 2));d=mj.MjData(m)
  a=np.load(out/f'{n}_{t}.npy');m.vis.headlight.ambient[:]=.56
  for g in range(20):m.geom_rgba[g,:3]=[1,.5,.1] if g==19 else [.22,.74,.73] if g in [3,18] else [.61,.73,.88]
  views.append((m,d,mj.Renderer(m,380,370),a,ini,r))
 end=len(a)-1
 for s in [0]*8+list(range(0,end,7))+[end]*24:
  im=Image.new('RGB',(1520,720),'#102032');pen=ImageDraw.Draw(im)
  def label(x,y,text,color='#e8f3fa'):pen.text((x,y),text,font=font,fill=color,anchor='mm')
  phase=('Tracking' if s>=400 else 'Approach') if press else ('Preload' if s<(300 if t=='fragile' else 350) else 'Free sphere')
  label(760,25,f'{title}     /     {s+1} ms     /     {phase}')
  for j,(m,d,ren,a,ini,r) in enumerate(views):
   x=190+j*380;b=a[s];label(x,68,pilot[j]);d.qpos[:]=b[:m.nq];mj.mj_forward(m,d)
   cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=ini[25:28];cam.azimuth=150 if press else 220;cam.elevation=67 if press else 46;cam.distance=.165 if press else .18
   ren.update_scene(d,camera=cam);im.paste(Image.fromarray(ren.render()),(x-185,90))
   force=a[:,35] if press else a[:,32:51].sum(1);cap=1 if press else 2;left=x-156
   label(x,500,('Tip %.3f N   /   Plate %+.2f mm'%(b[35],b[25]*1000)) if press else 'Total %.2f N   /   Shift %.2f mm'%(force[s],b[52]))
   pen.rectangle((left,535,left+312,627),fill='#223b50')
   def ypos(f):return 627-min(f/cap,1)*92
   if press:pen.rectangle((left,ypos(.6),left+312,ypos(.4)),fill='#346863')
   if t=='fragile':pen.line((left,ypos(1.5),left+312,ypos(1.5)),fill='#ff9771',width=2)
   if s:
    for line,c in [(force,'#51dbcc')]+([(a[:,54],'#fbb561')] if t=='load' else []):
     pen.line([(left+312*k/end,ypos(line[k])) for k in range(s+1)],fill=c,width=2)
   label(x,663,('PASS' if r['passed']=='1' else 'FAIL') if s==end else ('Extra load %.2f N'%b[54] if t=='load' else ('Tracking error %+.3f N'%(b[35]-.5) if press else 'Peak %.2f N'%max(force[:s+1]))),'#8bded2')
  label(760,700,'Force scale 0 - %d N   /   '%cap+('Shaded: target band' if press else 'Orange: added load' if t=='load' else 'Orange: break threshold')+'   /   Slow replay')
  pr.stdin.write(im.tobytes())
 for _,_,ren,*_ in views:ren.close()
pr.stdin.close();assert pr.wait()==0

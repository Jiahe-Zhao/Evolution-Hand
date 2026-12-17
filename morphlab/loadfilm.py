import os
os.environ['MUJOCO_GL']='egl'
from morphlab.load90 import *
from PIL import Image,ImageDraw,ImageFont
import matplotlib.font_manager as fm,subprocess
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1520x660','-r','15','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(out/'comparison.mp4')],stdin=subprocess.PIPE)
data=read(out/'loads.csv');views=[]
for n in hands:
 row=next(r for r in data if r['hand']==n and r['shape']=='cylinder' and r['mm']=='50' and r['mode']=='control' and r['reason']=='ok')
 m,d,pos,peak=prepare((n,'cylinder',50,row['code']))
 m.vis.headlight.ambient[:]=.55;m.vis.headlight.diffuse[:]=.5
 for g in range(20):m.geom_rgba[g,:3]=[.98,.57,.14] if g==19 else [.08,.73,.65] if g<16 and g%4==0 else [.56,.72,.88]
 views.append((m,d,pos,peak,mj.Renderer(m,340,370)))
with open(out/'traces.csv','w') as f:
 w=csv.writer(f);w.writerow('hand mode ms palm_N thumb_N shift_mm angle_deg peak_mm Fx_N Fy_N Fz_N Tx_Nm Ty_Nm Tz_Nm'.split())
 for mode,L,title in [('weight',.25,'Vertical   /   extra 0.25 N'),('shear+',.125,'Shear   /   +X   0.125 N'),('normal+',.25,'Outward   /   +Y   0.25 N'),('twist+',.5,'Rotation   /   +Z   5 mNm'),('offset+',.25,'Offset   /   0.25 N at +15 mm')]:
  tracks=[]
  for j,(m,d,pos,peak,ren) in enumerate(views):
   row,a=branch(m,d,pos,peak,mode,L,True);tracks.append((row,a))
   for t,v in enumerate(a):w.writerow([hands[j],mode,t+1,v[37],v[36],v[39],v[40],v[38],*v[41:]])
  for s in [*range(0,650,13),*[649]*13]:
   im=Image.new('RGB',(1520,660),'#101d2a');pen=ImageDraw.Draw(im)
   def label(x,y,t,col='#edf4ff'):pen.text((x,y),t,fill=col,font=font,anchor='mm')
   label(760,30,f'P2     |     50 mm cylinder    50 g     •     {title}    •    {s+1} ms')
   for j,(m,d,pos,peak,ren) in enumerate(views):
    x=190+380*j;row,a=tracks[j];k=min(s,len(a)-1);v=a[k]
    label(x,69,hands[j]);state=mj.MjData(m);state.qpos[:]=v[:32];mj.mj_forward(m,state)
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.azimuth=90;cam.elevation=-47;cam.lookat[:]=[.055,.032,.014];cam.distance=.245
    ren.update_scene(state,camera=cam);im.paste(Image.fromarray(ren.render()),(x-185,90))
    label(x,454,'Max shift %.2f mm   |   %.1f deg'%(v[39],v[40]))
    label(x,486,'Palm %.2f N    Thumb %.2f N'%(v[37],v[36]),'#6eeadb')
    pen.rectangle((x-160,514,x+160,557),fill='#263749')
    for col,idx in [('#6eeadb',37),('#ffac54',36)]:
     if k:pen.line([(x-160+i*320/649,556-40*min(a[i][idx]/4,1)) for i in range(0,k+1,2)],fill=col,width=2)
    result=row[2].upper() if s>=len(a)-1 else ('RAMP' if s<150 else 'HOLD')
    label(x,588,result,'#6eeadb' if result=='OK' else '#ffac54' if s>=len(a)-1 else '#edf4ff')
   label(760,632,'Independent trials   /   Palm (teal) and thumb (orange) normal force 0–4 N   /   GRIP = contact criterion lost')
   pr.stdin.write(im.tobytes())
for *_,r in views:r.close()
pr.stdin.close();assert pr.wait()==0

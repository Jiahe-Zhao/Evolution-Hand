import os
os.environ['MUJOCO_GL']='egl'
from morphlab.palmbatch import *
from PIL import Image,ImageDraw,ImageFont
import matplotlib.font_manager as fm,subprocess
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
big=ImageFont.truetype(fm.findfont('DejaVu Sans',fontext='ttf'),25)
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1520x650','-r','15','-i','-','-c:v','libx264','-crf','21','-pix_fmt','yuv420p',str(root/'palm.mp4')],stdin=subprocess.PIPE)
sel=list(csv.DictReader(open(root/'selected.csv')))
for h,D in bank:
 views=[]
 for n in hands:
  row=next(r for r in sel if r['name']==n and r['shape']==h and int(r['mm'])==D)
  k=row['trial'];a=np.load(root/f'check{n}{h}{D}_{k}.npy');m,d=model(n,h,D)
  m.vis.headlight.ambient[:]=.53;m.vis.headlight.diffuse[:]=.52
  for g in range(20):
   m.geom_rgba[g,:3]=[.98,.57,.14] if g==19 else [.08,.73,.65] if g<16 and g%4==0 else [.56,.72,.88]
  r=mj.Renderer(m,360,370);views.append((m,d,r,a,row))
 for s in [*range(0,1200,20),*[1199]*13]:
  im=Image.new('RGB',(1520,650),'#101d2a');pen=ImageDraw.Draw(im)
  def label(x,y,t,col='#f2f6ff',font=font):pen.text((x,y),t,fill=col,anchor='mm',font=font)
  label(760,30,f'P2     /     {h.upper()}   {D} mm     •     50 g      |      '+(f'Closing     {s+1} ms' if s<700 else f'Free hold     {s-699} ms'),font=big)
  for j,(m,d,r,a,row) in enumerate(views):
   b=a[s];x=j*380+190;d.qpos[:]=b[:32];mj.mj_forward(m,d)
   cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.azimuth=90;cam.elevation=-55;cam.lookat[:]=[.055,.03,.014];cam.distance=.242
   r.update_scene(d,camera=cam)
   im.paste(Image.fromarray(r.render()),(x-185,97))
   label(x,72,hands[j],font=big)
   label(x,483,'Palm normal    %.2f N'%b[37],'#6eeadb')
   label(x,512,'Palm lift    %+.2f N'%b[39] if s>=700 else 'Object supported')
   label(x,541,'Max shift    %.2f mm'%(1000*np.linalg.norm(a[700:s+1,25:28]-a[0,25:28],axis=1).max()) if s>=700 else 'Closing fingers')
   pen.rectangle((x-165,569,x+165,609),fill='#253951')
   pen.line((x+27,569,x+27,609),fill='white')
   if s:pen.line([(x-165+330*i/1200,608-37*min(a[i,37]/2,1)) for i in range(0,s+1,4)],fill='#60ead0',width=2)
  label(760,630,'Teal = metacarpals     /     Palm normal force 0–2 N (clipped)     /     White line = support removed')
  if s==1199:im.save(root/f'{h}{D}.jpg')
  pr.stdin.write(im.tobytes())
 for m,d,r,a,row in views:r.close()
pr.stdin.close();assert pr.wait()==0

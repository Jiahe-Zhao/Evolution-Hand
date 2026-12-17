import os
os.environ['MUJOCO_GL']='egl'
from morphlab.pinch import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,matplotlib.font_manager as fm
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
rows=list(csv.DictReader(open(dest/'all.csv')))
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1520x960','-r','15','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(dest/'dual.mp4')],stdin=subprocess.PIPE)
picked=[]
for mode in modes:
 views=[]
 for n in hands:
  rs=[r for r in rows if r['name']==n and r['mode']==mode and r['passed']=='1']
  row=min(rs,key=lambda r:float(r['slip']));picked.append(row)
  a=np.load(dest/f"{n}_{mode}_{row['trial']}.npy");m,_=get(n);d=mj.MjData(m)
  m.vis.headlight.ambient[:]=.55;m.vis.headlight.diffuse[:]=.5
  for g in range(20):
   m.geom_rgba[g,:3]=[1,.52,.09] if g==19 else [.09,.75,.67] if g in ([18,2] if mode=='side' else [18,3,7] if mode=='tripod' else [18,3]) else [.51,.65,.78]
  r=mj.Renderer(m,330,370);views.append((m,d,r,a,len(rs)))
 for s in [*range(0,800,15),*[799]*10]:
  im=Image.new('RGB',(1520,960),'#0f1c2a');p=ImageDraw.Draw(im)
  def label(x,y,t,col='#edf4ff'):p.text((x,y),t,fill=col,font=font,anchor='mm')
  label(760,26,f'P2    /    {mode.upper()}     •     30 mm   12 g     |     '+(f'Closing    {s+1} ms' if s<300 else f'Free hold    {s-299} ms'))
  for j,(m,d,r,a,count) in enumerate(views):
   x=190+j*380;label(x,66,hands[j]+f'    /    {count} of 12')
   b=a[s];d.qpos[:]=b[:32];mj.mj_forward(m,d)
   cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=a[0,25:28];cam.azimuth=-70;cam.elevation=38;cam.distance=.185
   r.update_scene(d,camera=cam);im.paste(Image.fromarray(r.render()),(x-185,92))
   cam.azimuth=15;cam.elevation=-58
   r.update_scene(d,camera=cam);im.paste(Image.fromarray(r.render()),(x-185,430))
   label(x,788,'Peak %.2f mm     Shift %.2f mm'%(b[35],b[36]))
   label(x,817,' / '.join('%.2f'%f for f in b[32:35 if mode=='tripod' else 34])+' N','#6cebd4')
   p.rectangle((x-164,842,x+164,892),fill='#20344b');p.line((x-41,842,x-41,892),fill='white')
   if s:
    for l,col in enumerate(['#fcb260','#6cebd4','#aa9dff'][:3 if mode=='tripod' else 2]):
     p.line([(x-164+328*k/800,891-min(48,a[k,32+l]*16)) for k in range(0,s+1,3)],fill=col,width=2)
  label(760,926,'First batch best    |    Contact force 0–3 N    •    Thumb / Index / Middle    |    White line = support removed')
  pr.stdin.write(im.tobytes())
  if s==799:im.save(dest/f'{mode}.jpg')
 for _,_,r,_,_ in views:r.close()
pr.stdin.close();assert pr.wait()==0
with open(dest/'selected.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=picked[0].keys());w.writeheader();w.writerows(picked)

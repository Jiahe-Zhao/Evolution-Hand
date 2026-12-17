import os
os.environ['MUJOCO_GL']='egl'
from morphlab.indep import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,matplotlib.font_manager as fm
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
colors=['#efad56','#53cde0','#c6acff','#66d7a5','#ff8282']
def rgb(s):return np.array([int(s[i:i+2],16) for i in (1,3,5)])/255
views=[]
for n in pilot:
 m=mj.MjModel.from_binary_path(f'results/wrap/{n}/T5.mjb');d=mj.MjData(m);m.vis.headlight.ambient[:]=.55
 for g in range(19):m.geom_rgba[g,:3]=rgb(colors[tips.index(g)]) if g in tips else [.58,.71,.82]
 views.append((m,d,mj.Renderer(m,400,392)))
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x800','-r','24','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(out/'sync.mp4')],stdin=subprocess.PIPE)
rows=read(out/'pilot_validation.csv')
for task,title in zip(jobs,['Single finger','Asynchronous flexion','Adjacent isolation']):
 u,events=build(task,True);series=[]
 for n in pilot:
  a=np.load(out/f'{n}_{task}.npz')['a'];series.append((a,(a[:,idx]/[.85,1]).mean(2),next(r for r in rows if r['task']==task and r['name']==n)))
 for s in [0]*8+list(range(0,len(u),24))+[len(u)-1]*20:
  im=Image.new('RGB',(1600,800),'#101d2c');pen=ImageDraw.Draw(im)
  def label(x,y,t,c='#eff5ff'):pen.text((x,y),t,font=font,fill=c,anchor='mm')
  msg='  '.join(labels[i]+(' moves / '+labels[j]+' holds' if j>=0 else '') for i,j,k,l in events if k<=s<k+l)
  label(800,26,f'{title}    /    {s/1000:.2f} s    /    {msg or "settle"}')
  for col,((m,d,ren),(a,v,r)) in enumerate(zip(views,series)):
   x=200+400*col;label(x,68,pilot[col]);d.qpos[:]=a[s,:25];mj.mj_forward(m,d)
   cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=[.072,.028,0];cam.distance=.291;cam.elevation=-35;cam.azimuth=-90
   ren.update_scene(d,camera=cam)
   for c in ren.scene.camera:
    c.pos[:]=[.072,.028+.291*.819,-.291*.574];c.forward[:]=[0,-.819,.574];c.up[:]=[1,0,0]
   im.paste(Image.fromarray(ren.render()),(x-196,90))
   val='Held drift' if task=='isolate' else 'Idle drift'
   label(x,518,('Max timing error %.1f ms'%float(r['lag_ms']) if task=='async' else val+' %.2f mm'%float(r['idle_mm']))+'   |   '+r['events']+'/'+r['total'])
   for i in range(5):
    y=556+35*i;label(x-163,y,labels[i][:3],colors[i])
    pen.line((x-134,y+10,x+177,y+10),fill='#3c5164')
    def pts(t,limit):return [(x-134+311*k/len(u),y+10-23*t[k]) for k in range(0,limit,10)]
    pen.line(pts(u[:,i],len(u)),fill='#8390a0',width=2)
    if s>10:pen.line(pts(v[:,i],s),fill=colors[i],width=3)
  label(800,766,'Grey: target     /     Colour: measured flexion     /     Scores cover the full sequence     /     Slow replay')
  if s in [456,1032,6840]:im.save(out/f'{task}_{s}.jpg')
  pr.stdin.write(im.tobytes())
for m,d,ren in views:ren.close()
pr.stdin.close();assert pr.wait()==0

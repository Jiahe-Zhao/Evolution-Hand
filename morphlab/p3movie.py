import os
os.environ['MUJOCO_GL']='egl'
from morphlab import palmneutral as w
from morphlab.wrap import *
import subprocess
from PIL import Image
out=Path('results/p3')
def read(tag):return list(csv.DictReader(open(out/tag/'wrap.csv')))
ns=['H00','S034','P3G0','P3R0']
def movie():
 rows=[r for t in 'BGR' for r in read(t) if r['name'] in ns]
 def key(r):return (r['shape'],int(r['mm']),r['trial'])
 def score(k):
  a=[r for r in rows if key(r)==k]
  return sum(int(r['passed']) for r in a),sum(r['reason']!='init' for r in a),-abs(k[1]-50)
 w.root=out;w.hands=ns;v=[]
 for n in ns:
  m=mj.MjModel.from_binary_path('results/wrap/'+n+'/T5.mjb');d=mj.MjData(m);mj.mj_forward(m,d)
  m.vis.headlight.ambient[:]=.55;m.vis.headlight.diffuse[:]=.55
  m.vis.global_.offwidth=600;m.vis.global_.offheight=600
  for g in range(19):m.geom_rgba[g,:3]=[.1,.8,.7] if g>=16 else [.56,.73,.9]
  r=mj.Renderer(m,560,560);cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=[.064,.012,.014];cam.azimuth=90;cam.elevation=0;cam.distance=.30
  r.update_scene(d,camera=cam);Image.fromarray(np.rot90(r.render())).save(out/(n+'.png'));r.close()
 for h in ['sphere','cylinder']:
  shapes=sorted({key(r) for r in rows if r['shape']==h},key=score,reverse=True)
  shape,D,code=next(k for k in shapes if all(r['reason']!='init' for r in rows if key(r)==k))
  views=[]
  for n in ns:
   row=next(r for r in rows if key(r)==(shape,D,code) and r['name']==n)
   res=w.test((n,h,D,code));assert res[5]==row['reason'] and abs(res[7]-float(row['slip']))<1e-6
   a=np.load(out/f'final{n}{h}{D}_{code}.npy')
   m,d=model(n,h,D);m.vis.headlight.ambient[:]=.5;m.vis.headlight.diffuse[:]=.55
   for g in range(20):m.geom_rgba[g,:3]=[1,.51,.12] if g==19 else [.09,.77,.68] if g>=16 else [.56,.73,.9]
   ren=mj.Renderer(m,400,400);views.append((m,d,ren,a));v.append(dict(row,frames=len(a)))
  pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x400','-r','25','-i','-','-threads','3','-c:v','libx264','-crf','15','-pix_fmt','yuv420p',str(out/(h+'.mp4'))],stdin=subprocess.PIPE)
  for s in range(7,1200,8):
   pix=[]
   for m,d,r,a in views:
    d.qpos[:]=a[min(s,len(a)-1),:32];mj.mj_forward(m,d)
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=[.055,.032,.009];cam.azimuth=218;cam.elevation=-22;cam.distance=.264
    r.update_scene(d,camera=cam);pix.append(r.render())
   pr.stdin.write(np.hstack(pix).tobytes())
  pr.stdin.close();assert pr.wait()==0
  for m,d,r,a in views:r.close()
 with open(out/'clips.csv','w') as f:
  z=csv.DictWriter(f,fieldnames=v[0]);z.writeheader();z.writerows(v)
if __name__=='__main__':movie()

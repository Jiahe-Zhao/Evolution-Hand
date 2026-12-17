import os,subprocess
os.environ['MUJOCO_GL']='egl'
from morphlab.p26support import *
from PIL import Image,ImageDraw
m.vis.headlight.ambient[:]=.55;m.vis.headlight.diffuse[:]=.5
m.vis.global_.offwidth=640;m.vis.global_.offheight=520
for g,j in enumerate(roles(m,6)[1]):
 m.geom_rgba[g,:3]=[.16,.86,.68] if j==4 else [.54,.55,.97] if j==5 else [.58,.72,.93]
 if m.geom(g).name=='ulnar_thenar':m.geom_rgba[g,3]=0
m.geom_rgba[-1,:3]=[1,.57,.13]
r=mj.Renderer(m,520,640);cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=[.053,.036,.007];cam.azimuth=243;cam.elevation=-5;cam.distance=.218
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x520','-r','25','-i','-','-threads','3','-c:v','libx264','-crf','13','-pix_fmt','yuv420p',str(out/'ball_raw.mp4')],stdin=subprocess.PIPE)
tr=[]
for c,opt in [(orig,old),(best,x[-1])]:
 a=[];h=[];sim(m,d,6,o,c,a,opt,h);tr.append((a,h))
for s in range(4,1200,5):
 pix=[]
 for a,h in tr:
  i=min(s,len(a)-1);d.qpos[:]=a[max(0,i-1)];mj.mj_forward(m,d);r.update_scene(d,camera=cam)
  im=Image.fromarray(r.render());draw=ImageDraw.Draw(im)
  ca,cb=r.scene.camera;eye=(ca.pos+cb.pos)/2;v=ca.forward;up=ca.up;right=np.cross(v,up)
  def xy(p):
   y=p-eye;scale=260/np.tan(np.radians(m.vis.global_.fovy/2))/(y@v)
   return (int(320+scale*(y@right)),int(260-scale*(y@up)))
  xx,yy=xy(d.xpos[-1]);draw.line((xx-8,yy,xx+8,yy),'white',3);draw.line((xx,yy-8,xx,yy+8),'white',3)
  contacts=[c for c in d.contact if 26 in c.geom and min(c.geom) in [19,20,21] and c.dist<0]
  if contacts and h[i][13]>.01:
   pp=min(contacts,key=lambda c:abs((c.pos[2]-d.xpos[-1,2])*1000-h[i][1])).pos
   X,Y=xy(pp);draw.ellipse((X-7,Y-7,X+7,Y+7),'#00f8ae','white',2)
  pix.append(np.asarray(im))
 pr.stdin.write(np.hstack(pix).tobytes())
pr.stdin.close();assert pr.wait()==0;r.close()

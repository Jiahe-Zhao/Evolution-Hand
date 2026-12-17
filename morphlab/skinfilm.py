import os
os.environ['MUJOCO_GL']='egl'
from morphlab.rest6 import *
from PIL import Image,ImageDraw,ImageFont
import matplotlib.font_manager as fm, subprocess,sys
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),20)
n=sys.argv[1] if len(sys.argv)>1 else 'x5z44s-0.5h0.2t0.6'
def load(path):
 m=mj.MjModel.from_binary_path(str(path));d=mj.MjData(m)
 m.vis.global_.offwidth=540;m.vis.global_.offheight=540;m.vis.quality.offsamples=2
 m.vis.headlight.ambient[:]=.52;m.vis.headlight.diffuse[:]=.55
 for g in range(m.ngeom):
  key=m.geom(g).name
  m.geom_rgba[g,:3]=[.97,.53,.19] if 'thenar' in key or (Path(path).stem==n and key=='skin2') else [.9,.43,.16] if 'ulnar' in key else [.18,.68,.62] if 'link_1' in key else [.47,.67,.83]
 return m,d,mj.Renderer(m,540,540)
def render(hand,q,el=0):
 m,d,r=hand;d.qpos[:]=q;mj.mj_forward(m,d)
 cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.azimuth=-90;cam.elevation=el;cam.lookat[:]=[.056,.016,.027];cam.distance=.315
 r.update_scene(d,camera=cam)
 return Image.fromarray(np.rot90(r.render(),-1))
old=load('results/t6palm/z44a0.mjb');old2=load(out/f'{n}.mjb');new=load(out/'smooth/T6.mjb');old[2].close();old=old2;out0=out;out=out/'smooth'
def panel(a,b,txt,second=False):
 im=Image.new('RGB',(1100,650),'#111c2a');pen=ImageDraw.Draw(im)
 for i,(q,hand) in enumerate([(a,new if second else old),(b,new)]):
  im.paste(render(hand,q,40 if i and second else 0),(5+550*i,52))
  pen.text((275+550*i,27),(['Palm','Oblique'] if second else ['Collision shapes','Continuous skin'])[i],font=font,anchor='mm',fill='white')
 pen.text((550,620),txt,font=font,anchor='mm',fill='white');return im
a=b=np.load(out0/f'{n}.npy')
panel(a[0],b[0],'Open hand').save(out/'open.jpg')
panel(a[-1],b[-1],'Curl').save(out/'closed.jpg')
if True:
 pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1100x650','-r','15','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(out/'neutral.mp4')],stdin=subprocess.PIPE)
 for t in [*[0]*15,*range(0,800,13),*[799]*15]:
  pr.stdin.write(panel(a[t],b[t],f'Curl    {t+1} ms    /    both thumb commands = 0',True).tobytes())
 for i,name in enumerate(['Index','Middle','Ring','Little']):
  tr=np.load(out0/f'{n}_{i}own.npy');print(name,min(tr[-100:,1]),tr[-1,2])
  for t in [*range(0,650,18),*[649]*10]:
   q=tr[t,3:];pr.stdin.write(panel(q,q,f'{name}    /    {t+1} ms     /     Pad {tr[t,1]:.2f} N     /     Peak {tr[t,2]:.3f} mm',True).tobytes())
 pr.stdin.close();assert pr.wait()==0
for h in (old,new):h[2].close()

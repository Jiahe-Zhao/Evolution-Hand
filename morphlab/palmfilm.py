import morphlab.graspfilm as v
from morphlab.palm6 import *
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
m,d,*_=setup('z44a0',0)
pr=v.movie('palm.mp4',1200,650)
q=np.zeros(30);q[25:]=[-.68,.35,1,0,0]
for a in range(0,20,5):q[a+2:a+5]=[1.1,1.35,.8775]
trace=[];cnt=0;peak=0
for s in range(800):
 d.ctrl[:20]=q[:20]*min(s/550,1);d.ctrl[25:]=q[25:]*min(s/200,1);mj.mj_step(m,d);hit=False
 for c in d.contact:
  if c.dist<0:
   peak=max(peak,-1000*c.dist)
   if any(m.geom(g).name.startswith('ulnar') for g in c.geom):hit=True
 cnt+=hit;trace.append(d.qpos.copy())
print(cnt,peak,100*d.qpos[:20].reshape(4,5)[:,2:].sum()/q[:20].sum())
for i,title in enumerate(['Finger curl','Index','Middle','Ring','Little'],-1):
 a=np.array(trace) if i<0 else np.load(out/f'z44a0_{i}own.npy')
 if i>=0:print(i,a[-100:,1].min(),a[-1,2])
 for t in [*([0]*15 if i<0 else []),*range(0,len(a),18),*[len(a)-1]*10]:
  im=Image.new('RGB',(1200,650),'#f2f6fa');v.pen=ImageDraw.Draw(im);v.label(600,30,f'AX50   /   T6    •    Palm-mounted mirrored thumb    /    {title}     {t+1} ms')
  d.qpos[:]=a[t,-30:];mj.mj_fwdPosition(m,d)
  for j,angle in enumerate([0,58]):
   x=300+j*600;v.pen.rectangle((x-295,60,x+295,575),fill='white')
   B=Rotation.from_euler('x',angle,degrees=True).as_matrix()@np.array([[0,-1,0],[0,0,1],[1,0,0]])
   v.draw(m,d,[x-52,463],B,2690)
  v.label(600,611,'No bracket   /   extra thumb contact: 0 ms during curl' if i<0 else f'Pad {a[t,1]:.3f} N    /    Peak {a[t,2]:.3f} mm    /    min over final 100 ms: {a[-100:,1].min():.3f} N')
  pr.stdin.write(im.tobytes())
v.done(pr)

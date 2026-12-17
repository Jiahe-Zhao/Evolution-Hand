from morphlab.t6v3 import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,matplotlib.font_manager as fm
from scipy.spatial import ConvexHull
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),21)
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1320x650','-r','15','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(out/'compare.mp4')],stdin=subprocess.PIPE)
ranking=list(csv.DictReader(open(out/'rank.csv')))
valid={r['mount'] for r in csv.DictReader(open(out/'fist.csv')) if float(r['sweep'])<0 and int(r['hit_ms'])==0 and float(r['peak_mm'])<=.8}
best=next(r['name'] for r in ranking if r['name'] in valid)
hands=[]
for n in ['mirror',best,'y25z50']:
 folder=Path("results/t6inner") if n=="y25z50" else out
 m=mj.MjModel.from_binary_path(str(folder/f'{n}.mjb'));d=mj.MjData(m)
 q=np.zeros(30);q[25:]=[-.68,-.15,1,0,0]
 for a0 in range(0,20,5):q[a0+2:a0+5]=[1.1,1.35,.8775]
 peak=cnt=0;trace=[]
 for s in range(800):
  d.ctrl[:20]=q[:20]*min(s/550,1);d.ctrl[25:]=q[25:]*min(s/200,1);mj.mj_step(m,d);hit=False
  for c in d.contact:
   if c.dist>=0:continue
   peak=max(peak,-1000*c.dist)
   if any(m.geom(g).name.startswith('ulnar') for g in c.geom):hit=True
  cnt+=hit;trace.append(d.qpos.copy())
 print(n,cnt,peak,100*d.qpos[:20].reshape(4,5)[:,2:].sum()/q[:20].sum())
 hands.append((n,m,d,folder,np.array(trace),cnt,peak))
for i,title in enumerate(['Curl   /   same control','Index','Middle','Ring','Little'],-1):
 tracks=[trace if i<0 else np.load(folder/f'{n}_{i}own.npy') for n,m,d,folder,trace,cnt,peak in hands]
 end=len(tracks[0])-1
 for t in [*range(0,end,18),*[end]*10]:
  im=Image.new('RGB',(1320,650),'#f3f7fa');a=ImageDraw.Draw(im)
  def label(x,y,s,c='#163956'):a.text((x,y),s,fill=c,font=font,anchor='mm')
  label(660,26,f'T6    /    MuJoCo    •    {title}     /     {t+1} ms     •     Orange = second thumb')
  for j,((n,m,d,folder,trace,cnt,peak),tr) in enumerate(zip(hands,tracks)):
   x=220+440*j;label(x,69,'Mirror' if not j else 'Y %d    Z %d mm'%(int(n[1:3]),int(n[4:])));a.rectangle((x-216,99,x+216,555),fill='white')
   d.qpos[:]=tr[t,-30:];mj.mj_fwdPosition(m,d)
   if j:
    z0=x-34+int(n[4:])*1.88
    a.line([(x-34,497),(z0,497),(z0,437)],fill='#62768a',width=11)
    a.line([(z0,437),(z0,402)],fill='#869eb0',width=3)
    a.ellipse((z0-6,396,z0+6,408),fill='#163956')
   for g in np.argsort(d.geom_xpos[:,1]):
    l=m.geom_dataid[g]
    if l<0:continue
    u=m.mesh_vertadr[l];v=m.mesh_vert[u:u+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
    z=v[:,[2,0]]*[1880,-1880]+[x-34,431]
    name=m.geom(g).name
    a.polygon(list(map(tuple,z[ConvexHull(z).vertices])),fill='#dc7536' if 'ulnar' in name else '#158c86' if i>=0 and name.startswith(f'link_{i+2}_') else '#a7bfce',outline='#24445a',width=2)
   if i<0:
    label(x,586,'Full trial: '+str(cnt)+' ms interference');label(x,623,'Peak %.3f mm'%peak)
   else:
    label(x,586,'Pad %.3f N    |    Peak %.3f mm'%(tr[t,1],tr[t,2]))
    ok=min(tr[-100:,1])>.01 and tr[-1,2]<=.8
    if t==end:label(x,623,'PASS' if ok else 'NO PASS','#147965' if ok else '#b0412b')
  pr.stdin.write(im.tobytes())
pr.stdin.close();assert pr.wait()==0

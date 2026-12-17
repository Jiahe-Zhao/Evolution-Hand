from morphlab.wrapreport import *
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import ConvexHull
import subprocess,matplotlib.font_manager as fm
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
def movie(name,w,h):
 return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','15','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(dest/name)],stdin=subprocess.PIPE)
def points(m,d,g):
 l=m.geom_dataid[g]
 if l>=0:
  u=m.mesh_vertadr[l];v=m.mesh_vert[u:u+m.mesh_vertnum[l]]
 else:
  x,y,z=m.geom_size[g];t=np.linspace(0,2*np.pi,42)
  if m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER:v=np.array([[x*np.cos(a),x*np.sin(a),b] for a in t for b in [-y,y]])
  else:
   if not y:y=z=x
   v=np.array([[x*np.cos(a)*np.sin(b),y*np.sin(a)*np.sin(b),z*np.cos(b)] for a in t for b in t[::2]])
 return v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
def draw(m,d,center,B,scale):
 projected=[]
 for g in range(m.ngeom):
  name=m.geom(g).name
  v=(points(m,d,g)*scale)@B;z=v[:,:2]+center
  col='#e48837' if name=='obj' or name.startswith('ulnar') else '#2c9487' if 'link_1_' in name else '#92b1c7'
  projected.append((v[:,2].mean(),g,list(map(tuple,z[ConvexHull(z).vertices])),col))
 for _,g,p,col in sorted(projected):
  pen.polygon(p,fill=col,outline='#254459',width=1)
  if m.geom(g).name=='obj':outline=p
 if m.nu==25:pen.line(outline+[outline[0]],fill='#c75b18',width=2)
def label(x,y,s,c='#18344c'):pen.text((x,y),s,font=font,anchor='mm',fill=c)
def done(pr):
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':
 rows=list(csv.DictReader(open(dest/'detail.csv')));pr=movie('wrap.mp4',1520,680)
 B=Rotation.from_euler('x',28,degrees=True).as_matrix() if False else R.from_euler('x',28,degrees=True).as_matrix()
 B=B@np.diag([1,-1,1])
 with open(dest/'selected.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
  for h in ['sphere','cylinder']:
   for D in (30,50,70):
    hs=[]
    for n in hands:
     rs=[r for r in rows if (r['name'],r['shape'],r['mm'])==(n,h,str(D)) and r['reason']!='init']
     row=max(rs,key=lambda r:(int(r['wrap']),int(r['pass']),float(r['peak_mm'])<=.8,-float(r['slip_mm']),-float(r['peak_mm'])))
     w.writerow(row);m,d=model(n,h,D);k=row['trial'];l=int(row['speed']);a=np.load(Path(['results/wrap','results/wrapslow'][l])/f'{n}{h}{D}_{k}.npy')
     hs.append((n,m,d,row,a,[450,780][l],sum(int(r['wrap']) for r in rs)))
    for t in range(60):
     im=Image.new('RGB',(1520,680),'#eef3f7');pen=ImageDraw.Draw(im)
     label(760,29,f'AX50    /    {h.upper()}   {D} mm    •    50 g    •    '+('Closing  /  phase aligned' if t<26 else f'Unsupported   {min(500,(t-26)*20+1)} ms'))
     for j,(n,m,d,row,a,L,num) in enumerate(hs):
      x=190+380*j;pen.rectangle((x-186,60,x+186,612),fill='white');label(x,86,n+'    |    '+str(num)+' / 96')
      step=int(t*L/26) if t<26 else L+min(499,(t-26)*20);b=a[min(step,len(a)-1)];d.qpos[:]=b[:32];mj.mj_fwdPosition(m,d)
      draw(m,d,[x-101,360],B,1850)
      slip=np.linalg.norm(b[25:28]-a[0,25:28])*1000
      label(x,480,f'Shift {slip:.1f} mm  |  Peak {b[-1]:.2f} mm')
      label(x,518,f'Thumb {b[36]:.2f} N   /   Fingers {sum(b[32:36]>.01)}')
      if t>=51 or step>=len(a):
       ok=int(row['wrap']);label(x,572,'WRAP PASS' if ok else ('HOLD ONLY' if int(row['pass']) else 'FAIL  /  '+row['reason'].upper()),'#147963' if ok else '#b33e25')
     label(760,646,'MuJoCo   •   Best trial per hand   /   orange outline = object   /   stop at 40 mm displacement')
     pr.stdin.write(im.tobytes())
 done(pr)

from morphlab.p2ik import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,matplotlib.font_manager as fm
from scipy.spatial import ConvexHull
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),21)
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1320x720','-r','12','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(out/'sync.mp4')],stdin=subprocess.PIPE)
with open(out/'forces.csv','w') as f:
 print('hand,finger,ms,distal_N,pad_N,peak_mm',file=f)
 for i in range(4):
  hands=[]
  for n in ['H00','S044','S124']:
   m,d,*_=setup(n,i);tr=np.load(out/f'{n}_{i}own.npy');hands.append((n,m,d,tr))
   for s,row in enumerate(tr):print(n,i,s+1,*row[:3],sep=',',file=f)
  for t in list(range(0,650,16))+[649]*9:
   im=Image.new('RGB',(1320,720),'#f3f7fa');a=ImageDraw.Draw(im)
   def label(x,y,s,c='#163956'):a.text((x,y),s,fill=c,font=font,anchor='mm')
   label(660,26,'AX50    /    MuJoCo    •    Thumb + '+['INDEX','MIDDLE','RING','LITTLE'][i]+f'    /    {t+1:03d} ms    •    Rigid contact')
   for j,(n,m,d,tr) in enumerate(hands):
    x=220+j*440;d.qpos[:32]=tr[t,3:];mj.mj_fwdPosition(m,d);r=d.xmat[8].reshape(3,3)
    a.rectangle((x-215,87,x+215,567),fill='white')
    label(x,65,n+('   +99 ms ring' if i==2 and not j else ''))
    for g in sorted(range(6,25),key=lambda g:d.geom_xpos[g]@r[:,1]):
     l=m.geom_dataid[g];u=m.mesh_vertadr[l];v=(m.mesh_vert[u:u+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[8])@r
     z=v[:,[2,0]]*[2160,-2160]+[x,508]
     a.polygon(list(map(tuple,z[ConvexHull(z).vertices])),fill='#dc7536' if g>=22 else '#158c86' if 6+4*i<=g<=9+4*i else '#a7bfce',outline='#24445a',width=2)
    label(x,590,f'Pad {tr[t,1]:.3f} N    |    Peak {tr[t,2]:.3f} mm')
    a.rectangle((x+130,613,x+200,660),fill='#cde9dc')
    a.line([(x-200+400*k/649,660-min(46,15*p)) for k,p in enumerate(tr[:t+1,1])],fill='#07847e',width=3)
    label(x,690,'PASS    /    min %.3f N'%min(tr[-100:,1]) if t==649 else 'Final 100 ms in green')
   if t==649:im.save(out/f'panel{i}.png')
   pr.stdin.write(im.tobytes())
pr.stdin.close();assert pr.wait()==0

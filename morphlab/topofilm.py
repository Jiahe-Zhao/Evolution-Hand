from morphlab.variable import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,matplotlib.font_manager as fm
from scipy.spatial import ConvexHull
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),21)
hands=[]
for n in (4,5,6):
 m=mj.MjModel.from_binary_path(str(root/f'T{n}.mjb'));d=mj.MjData(m)
 tr=np.load(root/f'T{n}trace.npy')
 hands.append((m,d,tr))
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1320x650','-r','12','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(root/'topo.mp4')],stdin=subprocess.PIPE)
for t in range(80):
 im=Image.new('RGB',(1320,650),'#f3f7fa');a=ImageDraw.Draw(im)
 a.text((36,24),f'Mineral V3    /    Newton GPU     |    {(t+1)*10} ms     |    Fixed wrist, rigid collision geometry',fill='#1f4057',font=font)
 for i,(m,d,tr) in enumerate(hands):
  d.qpos[:]=tr[t];mj.mj_fwdPosition(m,d)
  for g in np.argsort(d.geom_xpos[:,1]):
   l=m.geom_dataid[g];u=m.mesh_vertadr[l];v=m.mesh_vert[u:u+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
   z=v[:,[2,0]]*[2080,-2080]+[220+440*i,503]
   name=m.geom(g).name
   a.polygon(list(map(tuple,z[ConvexHull(z).vertices])),fill='#db7739' if 'ulnar' in name else '#107f82' if 'link_1_' in name else '#6895b4',outline='#24445a',width=2)
  a.text((220+i*440,564),f'{i+4} digits    /    {17+[0,4,9][i]} actions',anchor='mm',fill='#24445a',font=font)
 a.text((660,616),'Orange: mirrored thumb    |    '+('All fingers flex' if t<50 else 'Only mirrored thumb extends'),anchor='mm',fill='#af5426',font=font)
 if t in (0,49,79):im.resize((792,390)).save(root/f'view{t}.png')
 pr.stdin.write(im.tobytes())
pr.stdin.close();assert pr.wait()==0

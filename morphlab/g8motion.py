from pathlib import Path
import numpy as np,mujoco as mj,subprocess
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation as R
import matplotlib.font_manager as fm
root=Path('results/gen8')
a=np.load('results/morphlab/audit.npz')
qs=a['q'];valid=a['z'].max((1,2))<.0001
b=np.load('results/morphlab/rt0.npy')
valid&=(b[:,2]>0)&(b[:,3]>0)&(b[:,4]>0)
q=qs[np.argmin(np.where(valid,b[:,2],999))]
print(q)
curl=np.zeros(32);curl[26]=-.55
for i in [8,13,18,23]:curl[i:i+3]=[.55,.8,.52]
hands=[]
for i in range(12):
 path=root/f'H{i:02d}';s=np.load(path/'skin.npz');m=mj.MjModel.from_binary_path(str(path/'scene.mjb'));d=mj.MjData(m)
 names=list(s['bone_names']);bi=s['bone_indices'];w=s['weights'];rest=s['rest_body_q'];v=s['vertices']
 mapping=[next((j for j in range(m.nbody) if m.body(j).name.endswith('Geometry_'+n)),0) for n in names]
 rot=R.from_quat(rest[:,3:]).as_matrix()
 loc=np.einsum('nki,nkij->nkj',v[:,None]-rest[bi,:3],rot[bi])
 hands.append((m,d,np.array(mapping),bi,w,loc,rot[7]))
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),20)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1120x900','-r','15','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',str(root/'motion.mp4')],stdin=subprocess.PIPE)
for frame in range(120):
 im=Image.new('RGB',(1120,900),'#f3f7fa');dr=ImageDraw.Draw(im)
 t=(frame%60)/59;alpha=min(1,1.5*(1-abs(2*t-1)));pose=(curl if frame<60 else q)*alpha
 dr.text((30,10),'Mineral V3   /   '+('Flexion' if frame<60 else 'Opposition approach')+'   |   FK preview     -     red: penetration > 0.8 mm',fill='#203952',font=font)
 for i,(m,d,mp,bi,w,loc,rot) in enumerate(hands):
  d.qpos[:32]=pose;mj.mj_fwdPosition(m,d)
  pen=max([0]+[-1000*c.dist for c in d.contact if min(c.geom)>=6 and max(c.geom)<25])
  r=d.xmat.reshape(-1,3,3);mat=r[8]@rot.T
  v=np.zeros((len(loc),3))
  for j in np.unique(bi):
   l,k=np.where(bi==j);v[l]+=w[l,k,None]*(loc[l,k]@r[mp[j]].T+d.xpos[mp[j]])
  v=(v-d.xpos[8])@mat
  x=140+i%4*280;y=252+i//4*280
  u=(x+v[:,2]*1360).astype(int);z=(y-v[:,0]*1360).astype(int)
  import PIL.ImageFilter
  tile=np.zeros((264,270),np.uint8);np.maximum.at(tile,((z-y+210).clip(0,263),(u-x+135).clip(0,269)),np.clip(135+v[:,1]*1300,45,240).astype(np.uint8))
  mask=Image.fromarray(tile).filter(PIL.ImageFilter.MaxFilter(3));im.paste('#00607b',(x-135,y-210,x+135,y+54),mask)
  dr.text((x-84,y+18),f'H{i:02d}    {pen:.2f} mm',fill='#b53022' if pen>.8 else '#193957',font=font)
 if frame in (28,90):im.resize((560,450)).save(root/f'{frame}.png')
 proc.stdin.write(im.tobytes())
proc.stdin.close();assert proc.wait()==0

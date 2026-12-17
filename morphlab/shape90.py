import sys
from morphlab.disc import *
from PIL import Image,ImageDraw
import json
out=folder/'shape';out.mkdir(exist_ok=True)
data=[]
for n in ['H00','S072','S027','S095']:
 f='results/'+('gen8/' if n=='H00' else 'stress128/')+n+'/'
 a=np.load(f+'skin.npz');v=a['vertices']*1000;faces=a['faces'].reshape(-1,3)
 m=disc(n);d=mj.MjData(m);mj.mj_forward(m,d);j=d.xanchor[:25]*1000
 genes=json.load(open(f+'report.json'))['genome']
 data.append(dict(name=n,**genes,index_proximal=np.linalg.norm(j[3]-j[2]),index_middle=np.linalg.norm(j[4]-j[3]),thumb_proximal=np.linalg.norm(j[24]-j[23]),mcp_span_z=j[16,2]-j[1,2],skin_span_z=np.ptp(v[:,2]),lateral_actual=m.jnt_range[1,1]*180/np.pi))
 print(n,data[-1])
 if len(sys.argv)>1:
  M=Rotation.from_euler("x",42,degrees=True).as_matrix();v=v@M.T;j=j@M.T
 norm=np.zeros_like(v);tri=v[faces];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
 for i in range(3):np.add.at(norm,faces[:,i],fn)
 norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(1e-9)
 L=norm[faces].mean(1)@np.array([.38,.83,-.4])
 col=(np.array([85,123,156])+L[:,None]*np.array([103,89,78])).clip(22,242).astype(int)
 im=Image.new('RGB',(1440,1800),'#f2f6fa');pen=ImageDraw.Draw(im)
 def proj(x):return np.stack([750+x[...,2]*7.25,1540-x[...,0]*7.25],axis=-1).astype(int)
 xy=proj(tri)
 for i in tri[:,:,1].mean(1).argsort():pen.polygon(xy[i].ravel().tolist(),fill=tuple(col[i]))
 im.resize((720,900),Image.Resampling.LANCZOS).save(out/(n+("side" if len(sys.argv)>1 else "")+".png"))
 np.savetxt(out/(n+('side' if len(sys.argv)>1 else '')+'.txt'),proj(j)/2)
with open(out/'dimensions.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)

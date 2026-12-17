from morphlab.wtest import *
from scipy.spatial.transform import Rotation
root=Path('results/pfit');root.mkdir(exist_ok=True)
def place(m,d,D,x,z,angle):
 d.qpos[25:28]=[x*.001,.10,z*.001];d.qpos[28:]=np.roll(Rotation.from_euler('y',angle,degrees=True).as_quat(),1)
 for _ in range(9):
  mj.mj_fwdPosition(m,d)
  delta=min(mj.mj_geomDistance(m,d,g,19,.2,None) for g in [0,4,8,12])
  if abs(delta-.0002)<.00001:break
  d.qpos[26]-=delta-.0002
 return d.qpos[25:].copy()
if __name__=='__main__':
 for h in ['sphere','cylinder']:
  for D in [30,50,70]:
   m,d=model('H00',h,D)
   for x,z,a in [(40,10,0),(42,28,-25),(47,24,-40),(40,46,0),(50,40,-20)]:
    pos=place(m,d,D,x,z,a);ok=[g for q,p,g in poses(m,d) if g>0]
    print(h,D,x,z,a,round(pos[1]*1000,1),len(ok),round(max(ok,default=0),2),min([c.dist for c in d.contact if 19 in c.geom and min(c.geom)<16]+[0]))

from morphlab.rest6 import *
import mcubes,trimesh
from scipy.ndimage import gaussian_filter
n='x5z44s-0.5h0.2t0.6'
folder=out/'smooth';folder.mkdir(exist_ok=True)
m,d,*_=p.setup(n,0)
def field(P,weights=False):
 F=np.full(len(P),1000.);W={}
 def add(name,f,k):
  nonlocal F
  h=np.clip(.5+.5*(F-f)/k,0,1)
  F=F*(1-h)+f*h-k*h*(1-h)
  if weights:
   for w in W.values():w*=1-h
   W[name]=W.get(name,0)+h
 def cap(name,a,b,r,s,k,ratio=1):
  v=b-a;t=np.clip((P-a)@v/(v@v),0,1);delta=P-a-t[:,None]*v;delta[:,1]*=ratio
  add(name,np.linalg.norm(delta,axis=1)-r-(s-r)*t,k)
 x,y,z=P.T
 add('palm',((abs((x-12)/37)**2.6+abs((y-1)/11.8)**2.6+abs((z-8)/36)**2.6)**(1/2.6)-1)*12,5)
 for i in range(2,6):
  name=f'link_{i}_0';a=d.body(name).xpos*1000;b=d.body(f'link_{i}_1').xpos*1000
  cap(name,a,b,12,10,6)
 for pre in ['','ulnar_']:
  name=pre+'link_1_0';a=d.body(name).xpos*1000;b=d.body(pre+'link_1_1').xpos*1000
  cap(name,np.array([-9,5,27 if pre else -11]),a+.28*(b-a),12,14,10)
  cap(name,a,b,13,10,5)
 for i in [2,3,4,5,1,6]:
  pre='ulnar_link_1_' if i==6 else f'link_{i}_'
  r=np.array([10.2,9.3,8.6,8]) if i in [1,6] else np.array([9.1,8.3,7.7,7.1])*(.89 if i==5 else 1)
  for j in range(1,3 if i in [1,6] else 4):
   name=pre+str(j);a=d.body(name).xpos*1000
   last=j==(2 if i in [1,6] else 3)
   b=2*d.geom(name).xpos*1000-a if last else d.body(pre+str(j+1)).xpos*1000
   if last:b-=5*(b-a)/np.linalg.norm(b-a)
   cap(name,a,b,r[j-1],r[j],3 if j>1 else 4)
 return W if weights else F
def fmt(a):return ' '.join(map(str,np.ravel(a)))
if __name__=='__main__':
 step=1.65;start=np.array([-35,-28,-65]);shape=(119,72,110)
 P=np.indices(shape).reshape(3,-1).T*step+start
 F=np.concatenate([field(x) for x in np.array_split(P,10)]).reshape(shape)
 V,T=mcubes.marching_cubes(-gaussian_filter(F,.9),0)
 mesh=trimesh.Trimesh(V*step+start,T);trimesh.repair.fix_normals(mesh)
 print(mesh.is_watertight,mesh.body_count,len(V))
 V=mesh.vertices;W=field(V,True)
 from scipy.sparse import diags
 A=trimesh.graph.edges_to_coo(mesh.edges).astype(float)
 A=diags(1/np.asarray(A.sum(1)).ravel())@A
 xml=ET.parse(out/f'{n}.xml')
 for g in xml.iter('geom'):g.set('rgba','0 0 0 0')
 skin=ET.SubElement(ET.SubElement(xml.getroot(),'deformable'),'skin',name='continuous',vertex=fmt((V*.001).round(7)),face=fmt(mesh.faces),rgba='.63 .76 .82 1')
 for name,w in W.items():
  for _ in range(12):w=.4*w+.6*(A@w)
  ids=np.where(w>.0001)[0]
  if len(ids):ET.SubElement(skin,'bone',body=name,bindpos=fmt(d.body(name).xpos),bindquat=fmt(d.body(name).xquat),vertid=fmt(ids),vertweight=fmt(w[ids].round(6)))
 path=folder/'T6.xml';xml.write(path)
 model=mj.MjModel.from_xml_path(str(path));print(model.nskin,model.ngeom)
 mj.mj_saveModel(model,str(folder/'T6.mjb'))

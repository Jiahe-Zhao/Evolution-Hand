from morphlab import pinch as P,palmneutral as W,indep as I
from morphlab.variable import *
from scipy.spatial import ConvexHull
from scipy.sparse import coo_matrix,diags
from scipy.spatial import cKDTree
import copy,inspect,time
from functools import lru_cache
out=Path('results/p3')
orig=Path('results/wrap/H00')
tpl=ET.parse(orig/'T5.xml').getroot()
M=mj.MjModel.from_binary_path(str(orig/'T5.mjb'))
s=dict(np.load('results/gen8/H00/skin.npz',allow_pickle=True))
names=list(s['bone_names']);old=s['rest_body_q'].astype(float)
ids=s['bone_indices'];weights=s['weights'];owner=ids[np.arange(len(ids)),weights.argmax(1)]
v=s['vertices'].astype(float);f=s['faces'].reshape(-1,3)
def normals(x):return np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])
base=normals(v);edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);u,w=edges.T
A=coo_matrix((np.ones(len(u)),(u,w)),shape=(len(v),len(v))).tocsr();A=A+A.T;A=diags(1/np.maximum(1,np.array(A.sum(1)).ravel()))@A
tree=cKDTree(v)
def pos(n):return old[names.index(n),:3]
palm=R.from_quat(old[names.index('link_palm'),3:])
center=np.mean([pos(f'link_{i}_1')[2] for i in range(2,6)])
bind=[]
for z in np.unique(ids):
 w=(weights*(ids==z)).sum(1);mask=np.where(w>0)[0]
 bind.append((z,mask,w[mask,None],R.from_quat(old[z,3:]).inv().apply(v[mask]-old[z,:3])))
src=Path('morphlab/gen8.py').read_text()
exec('def smooth(dv):\n'+src[src.index(' for iteration in range(61)'):src.index(" s['vertices']=h.")].replace('tree=cKDTree(v)','pass')+' return dv\n')
def fmt(arr):return ' '.join(map(str,arr))
def create(g):
 th,long,width,radius,ratio,offset,angle,lat=g
 rest=old.copy();scales=np.ones((len(old),3));x=copy.deepcopy(tpl);dv=np.zeros_like(v)
 def change(n,t,a=None):
  body=x.find(f".//body[@name='{n}']");b=M.body(n)
  body.set('pos',fmt(b.pos+t))
  if a is not None:body.set('quat',fmt(quat(a.as_matrix()@rot(b.quat))))
 for i in range(1,6):
  prefix=f'link_{i}_'
  if i==1:
   a=R.from_euler('y',angle,degrees=True);turn=palm*a*palm.inv();t=np.array([offset,0,.015*offset**2])*.001
   change('thumb_cmc_base',t,a);pivot=pos('link_1_0')
   for n in ['thumb_cmc_base','thumb_cmc_rollbase','link_1_0','link_1_1','link_1_2']:
    z=names.index(n);rest[z,:3]=pivot+palm.apply(t)+turn.apply(old[z,:3]-pivot);rest[z,3:]=(turn*R.from_quat(old[z,3:])).as_quat()
  else:
   delta=np.array([0,0,(width-1)*(pos(prefix+'1')[2]-center)])
   change(prefix+'0',palm.inv().apply(delta))
   for k in range(4):rest[names.index(prefix+str(k)),:3]+=delta
   x.find(f".//joint[@name='digit_{i}_abduct']").set('range',fmt(np.deg2rad([-lat,lat])))
  seg=[names.index(prefix+str(k)) for k in range(1,3 if i==1 else 4)]
  lengths=[np.linalg.norm(old[y,:3]-old[z,:3]) for z,y in zip(seg,seg[1:])]
  fractions=[th,th] if i==1 else [long*ratio,long*(1+(1-ratio)*lengths[0]/lengths[1]),long]
  for k,z in enumerate(seg):
   scales[z]=[radius,radius,fractions[k]]
   if k+1<len(seg):
    n=names[seg[k+1]];p=M.body(n).pos;change(n,p*(fractions[k]-1))
    rest[seg[k+1],:3]=rest[z,:3]+R.from_quat(rest[z,3:]).apply(p*fractions[k])
 for z,mask,w,l in bind:dv[mask]+=w*(R.from_quat(rest[z,3:]).apply(l*scales[z])+rest[z,:3]-v[mask])
 dv=smooth(dv);vol=0
 for mesh in x.find('asset'):
  n=mesh.get('name');z=names.index(n);ii=owner==z
  local=R.from_quat(rest[z,3:]).inv().apply(v[ii]+dv[ii]-rest[z,:3])
  hull=ConvexHull(local);vol+=hull.volume*1e6
  mesh.set('vertex',fmt(local[hull.vertices].astype('f').ravel()))
  body=x.find(f".//body[@name='{n}']/inertial");b=M.body(n)
  S=np.diag(scales[z]);Q=rot(b.iquat);L=Q@np.diag(b.inertia)@Q.T;C=S@(.5*np.trace(L)*np.eye(3)-L)@S
  vals,U=np.linalg.eigh(np.trace(C)*np.eye(3)-C);U[:,0]*=np.linalg.det(U)
  body.set('pos',fmt(S@b.ipos));body.set('quat',fmt(quat(U)));body.set('diaginertia',fmt(vals))
 return x,vol
def compile(x,h=None,D=0):
 if h:
  x=copy.deepcopy(x);x.find('compiler').set('inertiafromgeom','auto');b=put(x.find('worldbody'),'body',name='obj',pos=[0,.2,0]);put(b,'freejoint')
  put(b,'geom',name='obj',type=h,size=[D/2000,.065] if h=='cylinder' else [D/2000],mass=.05,friction=[.8,.005,.0001],solref=[.004,1])
 return mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'))
if __name__=='__main__':
 for n in ['S000','S034','S105','CloseV0']:
  t=time.time();g=list(json.load(open('results/stress128/'+n+'/report.json'))['genome'].values())
  x,vol=create(g);m=compile(x);b=mj.MjModel.from_binary_path('results/wrap/'+n+'/T5.mjb')
  print(n,vol,time.time()-t,[(k,np.max(abs(getattr(m,k)-getattr(b,k)))) for k in ['body_pos','body_quat','jnt_range','body_ipos','body_mass']])
exec(inspect.getsource(I.simulate).replace("m=mj.MjModel.from_binary_path(f'results/wrap/{n}/T5.mjb')","m=screenmodel"),vars(I))
exec(inspect.getsource(P.plan).replace('.0011 if mode','.0008 if mode'),vars(P))
LO=np.array([.75,.75,.75,.75,.8,-10,-25,0])
HI=np.array([1.3,1.3,1.3,1.25,1.2,10,25,30])
def evaluate(arg):
 id,g=arg;g=np.array(g);row=dict(id=id,g=g.tolist(),valid=False,score=[0.]*4)
 assert np.all(g>=LO) and np.all(g<=HI)
 try:x,vol=create(g)
 except ValueError as err:
  if 'unsafe triangles' not in str(err):raise
  return dict(row,reason='skin')
 m=compile(x);d=mj.MjData(m);mj.mj_forward(m,d);depth=max([0]+[-c.dist*1000 for c in d.contact])
 assert np.array_equal(m.body_mass,M.body_mass) and np.array_equal(m.exclude_signature,M.exclude_signature) and np.array_equal(m.actuator_forcerange,M.actuator_forcerange)
 if depth>.8:return dict(row,reason='overlap')
 I.screenmodel=m
 def model(n,h,D):
  a=compile(x,h,D);return a,mj.MjData(a)
 P.get.cache_clear();P.model=W.model=model
 ind=[I.simulate(id,t,0,False)[0] for t in ['single','async']]
 pinch=[P.run((id,t,k)) for t,k in zip(P.modes,[5,7,5,5])]
 wrap=[W.test((id,h,D,k)) for h,D,k in [('sphere',50,'f16'),('sphere',70,'f13'),('cylinder',50,'r26')]]
 def pin(r):return .75*r[3]+.25*(r[8]/100 if not r[7] and r[5]<=.8 and r[6]<=10 else 0)
 def hold(r):return .7*r[4]+.3*max(0,1-r[7]/10)*min(r[8]/2,1)*min(r[9]/.01,1) if r[6]<=.8 else 0
 score=[np.mean(list(map(pin,pinch))),np.mean(list(map(hold,wrap))),np.mean([r['events']/r['total'] if r['pen']<=.8 else 0 for r in ind]),100/(100+vol)]
 assert np.isfinite(score).all()
 return dict(row,valid=True,score=list(map(float,score)),vol=vol,depth=depth,pin=[r[4] for r in pinch],wrap=[r[5] for r in wrap],ind=[r['events'] for r in ind])

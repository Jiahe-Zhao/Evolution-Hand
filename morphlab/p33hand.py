from morphlab import p3fast as F,p26 as P,p32 as B
from morphlab.p26 import *
from morphlab.variable import quat,rot
root=Path('results/p33');root.mkdir(exist_ok=True)
keys='thumb fingers width radius ratio mount_mm angle_deg lateral_deg'.split()
lo=np.array([.84,.84,.94,.86,.9,-6,-15,4])
hi=np.array([1.18,1.16,1.10,1.09,1.1,6,15,23])
def fmt(a):return ' '.join(map(str,np.ravel(a)))
def make(t,g):
 x=copy.deepcopy(xml(t))
 if g is None:return x
 y,_=F.create(np.array(g))
 for b in x.findall('.//body'):
  name=b.get('name');mirror=name.startswith('ulnar_');n=name.removeprefix('ulnar_')
  if n=='palm':continue
  src=y.find(f".//body[@name='{n}']");assert src is not None
  if not mirror:
   for k in ('pos','quat'):b.set(k,src.get(k))
   b.find('joint').set('range',src.find('joint').get('range'))
  elif n=='thumb_cmc_base':
   p=np.fromstring(b.get('pos'),sep=' ');p+=np.array([g[5],0,-.015*g[5]**2])*.001;b.set('pos',fmt(p))
   b.set('quat',fmt(quat(R.from_euler('y',-g[6],degrees=True).as_matrix()@rot(np.fromstring(b.get('quat'),sep=' ')))))
  elif n=='link_1_2':b.set('pos',src.get('pos'))
  if not n.startswith('link_'):continue
  I=b.find('inertial');J=src.find('inertial')
  for k in ('pos','quat','diaginertia'):I.set(k,J.get(k))
  if mirror:
   A=np.diag([-1,1,1]);I.set('pos',fmt(A@np.fromstring(J.get('pos'),sep=' ')));I.set('quat',fmt(quat(A@rot(np.fromstring(J.get('quat'),sep=' '))@A)))
 for mesh in x.find('asset').findall('mesh'):
  name=mesh.get('name');n=name.removeprefix('ulnar_')
  if not n.startswith('link_'):continue
  v=y.find(f".//mesh[@name='{n}']").get('vertex')
  if name!=n:v=fmt(np.fromstring(v,sep=' ').reshape(-1,3)*[-1,1,1])
  mesh.set('vertex',v)
 return x
def build(arg):
 t,name,g=arg
 try:x=make(t,g)
 except ValueError as e:
  if 'unsafe triangles' in str(e):return 'skin'
  raise
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));d=mj.MjData(m);mj.mj_forward(m,d)
 if any(c.dist<0 for c in d.contact):return 'collision'
 assert m.nu==5*t and np.isfinite(m.body_inertia).all()
 (root/(name+'.xml')).write_bytes(ET.tostring(x))
 return 'ok'
@lru_cache(4)
def hand(name):return ET.parse(root/(name+'.xml')).getroot()
def task(arg):
 t,name,o=arg
 P.xml=xml if name.startswith('base') else lambda t:hand(name)
 try:rows=B.run((t,o))
 finally:P.xml=xml
 r=rows[0];s={a['test']:a['passed'] for a in rows}
 return dict(name=name,t=t,h=o['shape'],i=o['i'],valid=r['valid'],stable=r['passed'],all9=int(sum(s.values())==10),load=s.get('load20',0),push=int(all(s.get(j) for j in B.tests[3:7])),twist=int(all(s.get(j) for j in B.tests[7:])),**{j:r.get(j) for j in ['total_mJ','slip','depth','palm','wrap','dual','reason','tangent_mm']})
if __name__=='__main__':
 from collections import Counter
 rng=np.random.default_rng(3300)
 with Pool(18) as pool:
  for t in [4,5,6]:
   a=pool.map(build,[(t,f'test{t}_{i}',rng.uniform(lo,hi)) for i in range(30)])
   print(t,Counter(a))
   if 'ok' in a:print(task((t,f'test{t}_{a.index("ok")}',position(nominal('sphere')))))

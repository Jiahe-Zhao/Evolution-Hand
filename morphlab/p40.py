from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np,mujoco as mj
def fmt(x):return ' '.join(map(str,x))
def build(f,s,source='T5.xml',length=.076,radius=.0056,pitch=.014):
 assert 2<=f<=6 and 1<=s<=4
 x=ET.parse(source).getroot();x.set('model',f'H{f}{s}')
 x.find('compiler').set('inertiafromgeom','auto')
 palm=x.find('worldbody/body');thumb=palm.find("body[@name='thumb_cmc_base']")
 for a in list(palm):palm.remove(a)
 asset=x.find('asset')
 for a in list(asset):
  if not a.get('name','').startswith('link_1_'):asset.remove(a)
 for g in thumb.iter('geom'):g.set('rgba','.95 .58 .22 1')
 # Fixed palm, slots anchored at the index edge
 p=ET.SubElement(palm,'geom',name='palm_plate',type='box',pos='.014 0 .019',size='.0283 .005 .038',rgba='.21 .36 .48 1',friction='.8 .005 .0001')
 contact=x.find('contact');contact.clear()
 ET.SubElement(contact,'exclude',body1='palm',body2='link_1_0')
 act=x.find('actuator');ta=list(act)[-5:];act.clear()
 L=length/s
 for i in range(f-1):
  parent=palm
  for j in range(s):
   b=ET.SubElement(parent,'body',name=f'd{i}_{j}',pos=fmt([.048,0,-.006+pitch*i] if j==0 else [L,0,0]))
   def joint(kind,axis,limits):
    name=f'{kind}_{i}_{j}'
    ET.SubElement(b,'joint',name=name,type='hinge',axis=axis,range=limits,limited='true',armature='.0005',damping='.03')
    ET.SubElement(act,'position',name=name,joint=name,kp='4',kv='.08',forcerange='-0.8 0.8',forcelimited='true')
   if not j:joint('spread','0 -1 0','-.174533 .174533')
   joint('bend','0 0 1',fmt([0,min(1.5,4.5/s)]))
   ET.SubElement(b,'geom',name=b.get('name'),type='capsule',fromto=fmt([0,0,0,L,0,0]),size=str(radius),mass=str(.005/s),friction='.8 .005 .0001',solref='.005 1',solimp='.95 .99 .001',rgba=('.15 .70 .68 1' if j==s-1 else ['.77 .85 .89 1','.39 .57 .71 1'][j%2]))
   ET.SubElement(b,'site',name='end_'+b.get('name'),pos=fmt([L,0,0]),size='.0001',rgba='0 0 0 0')
   parent=b
 palm.append(thumb);act.extend(ta)
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'))
 # match P3 moving mass, total torque
 scale=.035947168405982666/m.body_mass[m.body_dofnum>0].sum()
 for body in palm.iter('body'):
  inertia=body.find('inertial')
  if inertia is not None:
   for k in ['mass','diaginertia']:inertia.set(k,fmt(np.fromstring(inertia.get(k),sep=' ')*scale))
  for g in body.findall('geom'):
   if g.get('mass'):g.set('mass',str(float(g.get('mass'))*scale))
 for v in act:v.set('forcerange',fmt(np.fromstring(v.get('forcerange'),sep=' ')*17.2/m.actuator_forcerange[:,1].sum()))
 return ET.tostring(x,encoding='unicode')
def schema(m):
 names=[m.joint(i).name for i in range(m.njnt)]
 idx=lambda name:m.joint(name).id
 roots=[int(n.split('_')[1]) for n in names if n.startswith('spread')]
 fingers=[[idx(n) for n in names if n.startswith(f'bend_{i}_')] for i in roots]
 return dict(spread=[idx(f'spread_{i}_0') for i in roots],bend=fingers,thumb=[i for i,n in enumerate(names) if not n.startswith(('bend','spread'))],tips=[m.geom(f'd{i}_{len(x)-1}').id for i,x in enumerate(fingers)],thumbtip=m.geom('link_1_2').id,palm=m.geom('palm_plate').id)

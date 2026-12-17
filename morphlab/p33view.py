import os
os.environ['MUJOCO_GL']='egl'
from morphlab.p33confirm import *
from PIL import Image
selected=[r for r in read('lock') if r['name'].startswith('G')][::2]
for r in selected:
 t=r['t']
 for label,x in [('base',xml(t)),('evo',hand(r['name']))]:
  m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));d=mj.MjData(m);mj.mj_forward(m,d)
  m.vis.headlight.ambient[:]=.55;m.vis.headlight.diffuse[:]=.53
  m.vis.global_.offwidth=600;m.vis.global_.offheight=600
  for i in range(m.ngeom):
   n=m.geom(i).name
   m.geom_rgba[i,:3]=[.09,.74,.68] if 'link_1_' in n else [.57,.74,.91]
   if n=='ulnar_thenar':m.geom_rgba[i,3]=0
  ren=mj.Renderer(m,540,540);cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
  cam.lookat[:]=[.067,.014,.012];cam.azimuth=270;cam.elevation=0;cam.distance=.289
  ren.update_scene(d,camera=cam);Image.fromarray(np.rot90(ren.render())).save(root/f'{label}{t}.png');ren.close()

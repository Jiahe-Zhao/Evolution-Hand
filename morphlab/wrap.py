from morphlab.variable import *
from multiprocessing import Pool
import csv
out=Path('results/wrap');out.mkdir(exist_ok=True)
hands=['H00','S062','S109','S092']
def build(n):
 f=out/n
 generate(5,('results/gen8/' if n=='H00' else 'results/stress128/')+n+'/scene.mjb',f)
 for shape in ['cylinder','sphere']:
  for D in (30,50,70):
   xml=ET.parse(f/'T5.xml')
   xml.find('compiler').set('inertiafromgeom','auto');b=put(xml.find('worldbody'),'body',name='obj',pos=[0,.2,0]);put(b,'freejoint')
   put(b,'geom',name='obj',type=shape,size=[D/2000,.065] if shape=='cylinder' else [D/2000],mass=.05,friction=[.8,.005,.0001],solref=[.004,1])
   m=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'));mj.mj_saveModel(m,str(f/f'{shape}{D}.mjb'))
def model(n,shape,D):
 m=mj.MjModel.from_binary_path(str(out/n/f'{shape}{D}.mjb'));return m,mj.MjData(m)
if __name__=='__main__':
 for n in hands:
  build(n);m,d=model(n,'sphere',50);mj.mj_forward(m,d);print(n,d.geom_xpos[[1,5,9,13,16,18]].round(3))
  if n=='H00':
   for q in [[-.68,0,0,0,0],[.7,.3,1,1,.7],[.7,.3,-1,1,.7],[.9,.6,0,1,.7]]:
    d.qpos[20:25]=q;mj.mj_forward(m,d);print(q,d.geom_xpos[16:19].round(3))

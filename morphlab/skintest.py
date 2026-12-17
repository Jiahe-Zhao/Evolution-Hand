from morphlab.rest6 import *
n='x5z44s-0.5h0.2t0.6'
ms=[mj.MjModel.from_xml_path(str(path)) for path in [out/f'{n}.xml',out/'smooth/T6.xml']]
for key in ['body_mass','body_inertia','geom_contype','geom_conaffinity','geom_friction','geom_size','jnt_range','actuator_gainprm']:
 assert np.array_equal(*[getattr(m,key) for m in ms]),key
def run(m):
 d=mj.MjData(m);q=np.zeros(30);trace=[];forces=[]
 for a in range(0,20,5):q[a+2:a+5]=[1.1,1.35,.8775]
 for s in range(800):
  d.ctrl[:]=q*min(1,s/550);mj.mj_step(m,d);trace.append(d.qpos.copy())
  for i,c in enumerate(d.contact):
   f=np.zeros(6);mj.mj_contactForce(m,d,i,f);forces.append([s,*c.geom,*f])
 return np.array(trace),np.array(forces)
for x,y in zip(*map(run,ms)):print(x.shape,np.max(np.abs(x-y)))

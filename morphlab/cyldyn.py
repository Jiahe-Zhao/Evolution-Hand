from morphlab.genplan import *
from morphlab import feedback25 as fb
import inspect,copy
dst=Path('results/dyngen');dst.mkdir(exist_ok=True)
def variant(n,D,case,t):
 D=t['D'];old,od=scene(n,t['shape'],D);od.qpos[-4:]=t.get('quat',[1,0,0,0]);old.opt.ccd_tolerance=1e-11;old.opt.ccd_iterations=120;od.qpos[:25]=t['q'];od.qpos[25:28]=t['center'];mj.mj_forward(old,od)
 if case=='base':return old,od,np.array(t['q']),np.arange(25),np.array(t['torque']),1
 xml=ET.parse(Path('results/wrap')/n/'T5.xml');x=xml.getroot()
 xml.find('compiler').set('inertiafromgeom','auto');b=put(xml.find('worldbody'),'body',name='obj',pos=[0,.2,0]);put(b,'freejoint')
 obj(x,b,t['shape'],D)
 if case.startswith('s'):
  act=x.find('actuator')
  for i in range(2,6):
   if str(i) not in case:continue
   body=x.find(f".//body[@name='link_{i}_0']");j=body.find('joint');h=copy.deepcopy(j);name=f'lat{i}'
   h.attrib.update(name=name,axis='0 1 0',range='-0.174532925 0.174532925')
   body.insert(list(body).index(j),h)
   a=act.find(f"position[@joint='arch_{i}']");a.set('forcerange','-0.5 0.5');e=copy.deepcopy(a);e.attrib.update(name=name,joint=name);act.append(e)
 else:
  tend=ET.SubElement(x,'tendon');weights=[.4,.6,.8,1.]
  for i in range(3):
   u,v=weights[i+1],-weights[i];s=np.hypot(u,v);u/=s;v/=s
   r=u*t['q'][i*5]+v*t['q'][i*5+5]
   f=ET.SubElement(tend,'fixed',stiffness=str(float(case)),damping='0.02',springlength=str(r))
   for a,c in [(i+2,u),(i+3,v)]:ET.SubElement(f,'joint',joint=f'arch_{a}',coef=str(c))
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));m.opt.ccd_tolerance=1e-11;m.opt.ccd_iterations=120;d=mj.MjData(m)
 ix=m.actuator_trnid[:,0];q=np.zeros(m.nu);q[ix[:25]]=t['q'];d.qpos[:m.nu]=q;d.qpos[-7:]=od.qpos[-7:];mj.mj_forward(m,d)
 assert np.allclose(d.geom_xpos,od.geom_xpos,atol=1e-9) and np.array_equal(m.body_mass,old.body_mass) and np.array_equal(m.exclude_signature,old.exclude_signature)
 assert np.allclose(d.geom_xmat,od.geom_xmat) and m.actuator_forcerange[:,1].sum()==old.actuator_forcerange[:,1].sum()
 tau=d.qfrc_bias[:m.nu].copy();tau[ix[:25]]=t['torque'];J=np.zeros((3,m.nv));ranks=[]
 for i,force in zip(t['active'],t['force_N']):
  c=min((c for c in d.contact if set(c.geom)=={i,19}),key=lambda c:c.dist)
  mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[i])
  tau[ix[25:]]+=J[:,ix[25:]].T@force
  if i in [0,4,8,12]:ranks.append(np.linalg.matrix_rank(J[:,:m.nu],tol=1e-9))
 assert np.all(abs(tau[ix])<=m.actuator_forcerange[:,1])
 return m,d,q,ix,tau,min(ranks)
s=inspect.getsource(fb.run)
s=s[:s.index(' m,d=model')]+''' case=mode;mode='vecfast'
 m,d,q,ix,tau,rank=variant(n,70 if n=='LH0020' else 50,case,t)
 p=np.array(t['center']);nu=m.nu;motion=effort=passive=0.
'''+s[s.index(' assert min'):]
s=s.replace("np.array(t['torque'])","tau").replace('[:25]','[:nu]').replace(',:25]',',:nu]').replace('[:25,','[:nu,').replace('3,25','3,nu').replace('zeros(25)','zeros(nu)').replace('[25:28]','[-7:-4]').replace('qpos[28]','qpos[-4]').replace('d.ctrl[:]=q+(bias+delta*v+offset)/4','d.ctrl[:]=(q+(bias+delta*v+offset)/4)[ix]').replace("f'{mode}_","f'{case}_").replace('return [mode,ID','return [case,ID').replace('A[-1,0]]','A[-1,0],rank,motion,effort,passive]').replace('  if dist>15','''  motion=max(motion,np.max(abs((u-q)[ix[25:] if nu>25 else ix[:20:5]])))
  effort=max(effort,np.max(abs(d.actuator_force)/m.actuator_forcerange[:,1]))
  if m.ntendon:passive=max(passive,max(abs(d.qfrc_spring)))
  if dist>15''')
cols=fb.cols
s=s.replace('np.savez_compressed(dst/', 'if False:np.savez_compressed(dst/')
s=s.replace('c=next(c for c in d.contact if set(c.geom)=={i,19})','c=min((c for c in d.contact if set(c.geom)=={i,19}),key=lambda c:c.dist)').replace("p=np.array(t['center'])",'p=d.xipos[-1].copy();quat=d.qpos[-4:].copy()').replace('mm=1000*(d.qpos[-7:-4]-p)','mm=1000*(d.xipos[-1]-p)').replace('abs(d.qpos[-4])','abs(d.qpos[-4:]@quat)').replace('return [case,ID','return [t["shape"],t["D"],case,ID')
exec(s)

if __name__=='__main__':
 import sys
 root=Path('results')/sys.argv[1]
 plans=[a for f in sorted(root.glob('*.json')) for a in json.load(open(f)) if a['data']]
 with Pool(22) as pool,open(dst/(sys.argv[1]+'.csv'),'w') as z:
  w=csv.writer(z);w.writerow(['shape','D',*next(csv.reader(open('results/arch25/results.csv')))])
  for r in pool.imap(run,[(a,mode) for mode in ['base','s5','s25','s2345'] for a in plans],chunksize=2):w.writerow(r);z.flush()

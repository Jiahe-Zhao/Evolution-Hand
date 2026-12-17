from morphlab.p2ik import *
import xml.etree.ElementTree as ET,csv
out=Path('results/t6palm');out.mkdir(exist_ok=True)
from scipy.spatial.transform import Rotation
positions={f'z{z}a{a}':(z,a) for z in [32,38,44] for a in [0,18,36]}
def build(n):
 z,ang=positions[n]
 xml=ET.parse('results/p1topo/T6.xml');root=xml.getroot()
 base=root.find(".//body[@name='ulnar_thumb_cmc_base']")
 x,y,_=map(float,base.get('pos').split());base.set('pos',f'{x} {y} {z/1000}')
 R=Rotation.from_quat(np.roll(np.fromstring(base.get('quat'),sep=' '),-1))
 base.set('quat',' '.join(map(str,np.roll((Rotation.from_euler('y',-ang,degrees=True)*R).as_quat(),1))))
 palm=root.find(".//body[@name='palm']")
 for i,(pos,size) in enumerate([('0 0 .004','.026 .012 .034'),('.014 .005 -.021','.024 .017 .016'),(f'.014 .005 {z/1500}',f'.024 .017 {z/2000}')]):
  ET.SubElement(palm,'geom',name='skin'+str(i),type='ellipsoid',pos=pos,size=size,contype='0',conaffinity='0',mass='0',group='2')
 path=out/f'{n}.xml';xml.write(path)
 m=mj.MjModel.from_xml_path(str(path));mj.mj_saveModel(m,str(path.with_suffix('.mjb')))
 for sweep in [0,-.5]:
  d=mj.MjData(m);q=np.zeros(m.nu);q[25]=sweep
  for a in range(0,20,5):q[a+2:a+5]=[1.1,1.35,.8775]
  peak=cnt=bp=0;trace=[]
  for s in range(800):
   d.ctrl[:]=q*min(s/550,1);mj.mj_step(m,d);hit=False
   for c in d.contact:
    if c.dist>=0:continue
    names=[m.geom(g).name for g in c.geom]
    peak=max(peak,-1000*c.dist)
    if any(k.startswith('brace') for k in names):bp=max(bp,-1000*c.dist)
    if any(k.startswith('ulnar') for k in names):hit=True
   cnt+=hit;trace.append(d.qpos.copy())
  np.save(out/f'{n}_{sweep}.npy',trace)
  yield [n,sweep,100*d.qpos[:20].reshape(4,5)[:,2:].sum()/q[:20].sum(),cnt,peak,bp]
def setup(n,i):
 m=mj.MjModel.from_binary_path(str(out/f'{n}.mjb'));d=mj.MjData(m);mj.mj_forward(m,d)
 gs=[m.geom('ulnar_link_1_2').id,m.geom(f'link_{i+2}_3').id];ids=m.geom_bodyid[gs];vs=[]
 for g,b in zip(gs,ids):
  l=m.geom_dataid[g];u=m.mesh_vertadr[l];v=(m.mesh_vert[u:u+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[b])@d.xmat[b].reshape(3,3)*1000;vs.append(v)
 return m,d,None,gs,ids,vs
def solve(case):
 n,i=case;m,d,lift,gs,ids,vs=setup(n,i);a=i*5
 ix=[25,26,27,28,29,a,a+1,a+2,a+3];lo,hi=m.jnt_range[ix].T
 rng=np.random.default_rng(322+i);res=[]
 def fk(x):
  d.qpos[ix]=x;d.qpos[a+4]=.65*x[-1];mj.mj_kinematics(m,d)
  return d.xmat[ids].reshape(2,3,3)
 def fun(x):
  r=fk(x);p=d.xpos[ids]*1000+(r@pads[:,:,None])[:,:,0];u=r[:,:,1]
  return np.r_[p[0]-p[1],4*(u[0]+u[1]),.25*x]
 for j in range(64):
  pads=[]
  for v in vs:
   z=rng.uniform(.34,.8)*v[:,2].max();sub=v[np.argsort(abs(v[:,2]-z))[:80]]
   pads.append([0,sub[:,1].max()-.25,z])
  pads=np.array(pads)
  x=least_squares(fun,rng.uniform(lo,hi),bounds=(lo,hi),max_nfev=65,ftol=1e-5).x
  cost=np.linalg.norm(fun(x));q=d.qpos[:30].copy()
  mj.mj_fwdPosition(m,d);gap=1000*mj.mj_geomDistance(m,d,*gs,.15,None)
  other=max([0]+[-1000*c.dist for c in d.contact if set(c.geom)!=set(gs)])
  res.append([cost,gap,other,*q])
 np.save(out/f'{n}_{i}.npy',res);r=np.array(res);print(case,r[:,:3].min(0),np.sum((r[:,2]<.8)&(np.abs(r[:,1])<2)),flush=True)
def plan(case):
 n,i=case;m,d,lift,gs,ids,vs=setup(n,i);a=i*5
 ix=[25,26,27,28,29,a,a+1,a+2,a+3];lo,hi=m.jnt_range[ix].T
 scores=np.load(out/f'{n}_{i}.npy');dist=np.empty(6);size=np.array([v.max(0) for v in vs]);res=[]
 def fun(x):
  d.qpos[ix]=x;d.qpos[a+4]=.65*x[-1];mj.mj_fwdPosition(m,d)
  gap=mj.mj_geomDistance(m,d,*gs,.2,dist)*1000
  r=d.xmat[ids].reshape(2,3,3)
  uv=np.einsum('bi,bij->bj',(dist.reshape(2,3)-d.xpos[ids])*1000,r)/size
  other=max([0]+[-1000*c.dist for c in d.contact if set(c.geom)!=set(gs)])
  return np.r_[gap+1,other*2,np.minimum(0,uv[:,1]-.48)*5,np.minimum(0,uv[:,2]-.3)*4,np.maximum(0,abs(uv[:,0])-.62)*4,.25*x]
 for j in np.argsort(scores[:,0]+abs(scores[:,1])+scores[:,2])[:14]:
  q=scores[j,3:];x=least_squares(fun,q[ix],bounds=(lo,hi),diff_step=1e-4,max_nfev=25,ftol=1e-4).x
  cost=np.linalg.norm(fun(x));q=d.qpos[:30].copy()
  res.append([cost,*q])
 np.save(out/f'{n}_{i}r.npy',res);print(case,min(x[0] for x in res),flush=True)
def run(case):
 n,i=case;m,d,lift,gs,ids,vs=setup(n,i);size=np.array([v.max(0) for v in vs]);w=np.zeros(6)
 tasks=[]
 tasks += [('ik',k,q) for k,q in enumerate(np.load(out/f'{n}_{i}r.npy')[:,1:])]
 for src in [n]:
  for k,q in enumerate(np.load(out/f'{src}_{i}r.npy')[:,1:]):
   for delay in [0,.22,-.22]:
    if src==n and not delay:continue
    tasks.append((src+'_'+str(delay),k,np.clip(q,*m.jnt_range[:30].T)))
 rows=[];best=(-1,)
 for mode,k,q in tasks:
  mj.mj_resetData(m,d);peak=ext=0;trace=[]
  for s in range(650):
   t=min(1,s/450);d.ctrl[:]=q*((3-2*t)*t*t); 
   if '_' in mode:
    delay=float(mode.split('_')[1]);u=np.clip((s/450-abs(delay))/(1-abs(delay)),0,1);sl=slice(25,30) if delay>0 else slice(0,20);d.ctrl[sl]=q[sl]*(3-2*u)*u*u
   mj.mj_step(m,d);f=p=0.
   for j,c in enumerate(d.contact):
    if c.dist>0:continue
    peak=max(peak,-1000*c.dist)
    if set(c.geom)!=set(gs):continue
    mj.mj_contactForce(m,d,j,w);f+=w[0]
    r=d.xmat[ids].reshape(2,3,3)
    uv=np.einsum('bi,bij->bj',(c.pos-d.xpos[ids])*1000,r)/size
    dot=(r[:,:,1]@c.frame[:3])*np.where(c.geom[0]==gs,[1.],[-1.])
    if (uv[:,1]>.3).all() and (uv[:,2]>.2).all() and (abs(uv[:,0])<.8).all() and min(dot)>.3:p+=w[0]
   trace.append([f,p,peak,*d.qpos[:30]])
  a=np.array(trace);lo=a[-100:,1].min();ok=int(lo>.01 and peak<=.8 and not ext)
  rows.append([n,i,mode,k,peak,ext,a[-100:,0].min(),lo,a[-100:,1].mean(),ok])
  rank=(ok,int(peak<=.8 and not ext),lo,a[-100:,0].mean(),-peak)
  if (mode=='ik' or mode.startswith(n)) and (ok,int(mode=='ik'),*rank)>best:
   best=(ok,int(mode=='ik'),*rank);np.save(out/f'{n}_{i}own.npy',a);winner=rows[-1]
 print(winner,flush=True);return rows
def worker(c):
 solve(c);plan(c);return run(c)
if __name__=='__main__':
 with open(out/'fist.csv','w') as f:
  w=csv.writer(f);w.writerow('mount sweep curl_pct hit_ms peak_mm brace_mm'.split())
  for n in positions:w.writerows(build(n))
 with Pool(14) as pool,open(out/'contact.csv','w') as f:
  w=csv.writer(f);w.writerow('hand finger mode trial peak_mm external distal_min_N pad_min_N pad_mean_N pass'.split())
  for rows in pool.imap(worker,[(n,i) for n in positions for i in range(4)]):w.writerows(rows);f.flush()

from morphlab.p32base import *
root=Path('results/p32')
tests=['still','load15','load20','X+','X-','Y+','Y-','T+','T-']
def save(name,a):
 with (root/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in a for k in r)));w.writeheader();w.writerows(a)
class Measure:
 def __init__(self,m,t,o):
  self.n,self.grp,_,_=roles(m,t);self.t=t;self.o=o;self.obj=m.ngeom-1;self.W=[];self.P=[];self.Q=[];self.J=np.zeros((3,m.nv));self.K=self.J.copy();self.f=np.zeros(6)
  self.th=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'ulnar_thenar');self.mg=o['mass']*.00981
  self.tan=self.energy=self.depth=self.peak=0.
 def __call__(self,m,d,i):
  t=self.t;n=self.n;F=np.zeros(t+2);Z=F.copy();D=[];total=vel=0.
  self.Q.append(d.qpos[-4:].copy());self.P.append(d.qpos[-7:-4].copy());self.energy+=abs(d.actuator_force*d.actuator_velocity).sum()
  for j,c in enumerate(d.contact):
   if c.dist>=0:continue
   self.depth=max(self.depth,-1000*c.dist)
   a,b=c.geom
   if max(a,b)!=self.obj:continue
   g=min(a,b);idx=t+1 if g==self.th else self.grp[g];assert idx>=0
   f=self.f;mj.mj_contactForce(m,d,j,f);self.peak=max(self.peak,f[0])
   if f[0]<1e-6:continue
   sign=1 if b==self.obj else -1
   F[idx]+=f[0];Z[idx]+=sign*(f[:3]@c.frame.reshape(3,3))[2]
   if i>=400 and idx<t and f[0]>.01:D.append((idx,sign*c.frame[:3]))
   mj.mj_jac(m,d,self.J,None,c.pos,m.nbody-1);mj.mj_jac(m,d,self.K,None,c.pos,m.geom_bodyid[g])
   v=(self.J-self.K)@d.qvel
   vel+=f[0]*np.linalg.norm(c.frame.reshape(3,3)[1:]@v);total+=f[0]
  self.tan+=vel/max(total,1e-9)
  if i>=400:
   dual=wrap=False
   for u,(g,v) in enumerate(D):
    for h,w in D[:u]:
     if g!=h and v@w<=-.17364817766693:
      wrap=True;dual|=g>=n and h>=n
   self.W.append([F.sum(),Z.sum(),Z[t],Z[n],Z[n+1] if t==6 else 0,Z[t+1],Z[:n].sum(),dual,wrap and sum(F[:t]>.01)>=3 and sum(F[:n]>.01)>=2,sum(F[:t]>.01),F[n]>.01 and t==6 and F[n+1]>.01])
 def end(self,d,depth,scale=1):
  p=np.array(self.P);s=np.linalg.norm(p-self.o['pos'][:3],axis=1)*1000
  dep=max(depth,self.depth);r=dict(ms=len(p),slip=s.max(),depth=dep,tangent_mm=self.tan,work_mJ=self.energy,peak_N=self.peak,passed=0)
  if len(p)!=500:return r
  w=np.array(self.W);drift=max(np.linalg.norm(p[-100:]-p[-101],axis=1))*1000
  mg=self.mg*scale;avg=w.mean(0)
  r.update(drift=drift,final=s[-1],rotation_deg=2*np.degrees(np.arccos(np.clip(abs(d.qpos[-4:]@self.o['pos'][3:]),0,1))),
   contact_ms=sum(w[:,0]>.01),support=avg[1]/mg,palm_share=avg[2]/mg,thumb_share=avg[3]/mg,mirror_share=avg[4]/mg,thenar_share=avg[5]/mg,digits_share=avg[6]/mg,
   palm=int(sum(w[:,2]>=.1*mg)>=90),dual=int(avg[7]>=.9) if self.t==6 else None,wrap=int(avg[8]>=.9),active=avg[9],twoTouch=int(avg[10]>=.9) if self.t==6 else None,
   dual_ms=sum(w[:,7]),wrap_ms=sum(w[:,8]),palm_ms=sum(w[:,2]>=.1*mg))
  r['passed']=int(s.max()<=10 and dep<=.8 and drift<=1 and r['contact_ms']>=90)
  return r
def branch(m,d,t,o,key,dep):
 a=copy.copy(d);meas=Measure(m,t,o);mg=meas.mg;w=a.xfrc_applied[-1];scale={'load15':1.5,'load20':2}.get(key,1.)
 for i in range(500):
  if key.startswith('load'):w[2]=-(scale-1)*mg*min(1,(i+1)/100)
  elif key!='still':w[{'X':0,'Y':1,'T':5}[key[0]]]=(.5 if key[1]=='+' else -.5)*mg*(o['D']/2000 if key[0]=='T' else 1.)*(i<80)
  mj.mj_step(m,a);meas(m,a,i)
  if np.linalg.norm(a.qpos[-7:-4]-o['pos'][:3])>.015:break
 r=meas.end(a,dep,scale)
 r.update(delta_mm=1000*np.linalg.norm(np.array(meas.P)-d.qpos[-7:-4],axis=1).max(),delta_deg=2*np.degrees(np.arccos(np.clip(abs(np.array(meas.Q)@d.qpos[-4:]).min(),0,1))))
 return r
def run(arg):
 t,o=arg;k=dict(t=t,shape=o['shape'],i=o['i']);m,d=scene(t,o,'equal')
 assert m.opt.timestep==.001 and np.allclose(m.opt.gravity,[0,0,-9.81])
 ctrl=plan(m,d,t,o);z=Measure(m,t,o);r=sim(m,d,t,o,ctrl,observe=z)
 row=dict(**k,test='base',legacy=r['ok'],reason=r['reason'],valid=r['valid'],total_mJ=r['work_mJ'],wholePeak=r['peak_N'],passed=0)
 if r['valid']:
  row.update(z.end(d,r['depth']));assert abs(row['slip']-r['slip'])<1e-7 and row['ms']==r['free_ms']
 rows=[row]
 if row['passed']:
  for b in tests:rows.append(dict(**k,test=b,**branch(m,d,t,o,b,row['depth'])))
 return rows
if __name__=='__main__':
 tag=sys.argv[1];O=json.load(open(out/'2603.json'))
 if tag=='pilot':O=O[:16]+[o for o in O if o['shape']=='sphere' and o['i']==89]
 with Pool(22) as pool:
  rows=[]
  for i,a in enumerate(pool.imap_unordered(run,[(t,o) for o in O for t in [4,5,6]])):
   rows+=a
   if i%200==0:print(i,len(rows))
  save(tag,sorted(rows,key=lambda r:(r['t'],r['shape'],r['i'],r['test'])))
  print(Counter(r['test'] for r in rows if r['passed']))

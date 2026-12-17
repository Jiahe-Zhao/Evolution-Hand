from morphlab.indep import *
import copy
def test(r):
 n=r['name'];p=int(r['profile']);task='isolate'
 m=mj.MjModel.from_binary_path(f'results/wrap/{n}/T5.mjb');d=mj.MjData(m)
 u,events=build(task,True);lead,spread,thumb=profiles[p]
 cmd=np.zeros((len(u),25));cmd[:,idx]=u[:,:,None]*[.85,1.];cmd[:,[4,9,14,19]]=u[:,1:]*.65
 cmd[:,20]=u[:,0]*.45;cmd[:,[1,6,11,16]]=spread*np.array([1,.33,-.33,-1]);cmd[:,20]+=thumb
 cmd=np.clip(cmd+lead*np.gradient(cmd,axis=0),*m.jnt_range.T)
 a=[];k=0
 for i,j,s,l in events:
  while k<s-2:
   d.ctrl[:]=cmd[k];mj.mj_step(m,d);k+=1
  b=copy.copy(d);pos=[];idle=[];hits=0
  while k<s+l+60:
   d.ctrl[:]=cmd[k];b.ctrl[:]=cmd[k];g=(i-1)%5;b.ctrl[g*5:g*5+5]=cmd[s-2,g*5:g*5+5]
   mj.mj_step(m,d);mj.mj_step(m,b)
   if k>=s:
    pos.append(d.geom_xpos[tips[j]].copy());idle.append(b.geom_xpos[tips[j]].copy())
    hits+=int(any(c.dist<0 and set(c.geom//4)=={g,(j-1)%5} for c in d.contact))
   k+=1
  a.append(dict(name=n,move=labels[i],hold=labels[j],direct_ms=hits,extra_mm=1000*np.linalg.norm(np.array(pos)-idle,axis=1).max(),idle_only_mm=1000*np.linalg.norm(np.array(idle)-idle[0],axis=1).max()))
 return a
if __name__=='__main__':
 with Pool(14) as pool:
  res=pool.map(test,[r for prefix in ['pilot','extra'] for r in read(out/(prefix+'_validation.csv')) if r['task']=='isolate'])
 write(out/'paired.csv',sum(res,[]))

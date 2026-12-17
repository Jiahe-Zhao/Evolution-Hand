from morphlab.p42search import *
def refine(m,o,plan):
 start,ids,base,opt,feas=plan
 q0,_,k,num,ok=opt
 if num!=2 or ok:return None
 d=mj.MjData(m);d.qpos[m.nu:]=o['pos'];obj=m.ngeom-1;mg=o['mass']*.00981
 groups=[np.where(ids==j)[0] for j in range(2)]
 def residual(q):
  d.qpos[:m.nu]=q;mj.mj_forward(m,d);points=[];gaps=[];geoms=[];normals=[]
  for group in groups:
   w=np.zeros(6);gap,g=min((mj.mj_geomDistance(m,d,g,obj,.3,None),g) for g in group)
   mj.mj_geomDistance(m,d,g,obj,.3,w)
   n=(w[3:]-w[:3])/gap if abs(gap)>1e-10 else np.zeros(3)
   points.append(w[3:]);normals.append(n);gaps.append(gap);geoms.append(g)
  a,b=np.array(points)-d.xipos[-1]
  return np.array([*np.subtract(gaps,.000015),(a[0]*b[1]-a[1]*b[0])/.05]),points,normals,geoms
 q=q0.copy()
 for it in range(16):
  r,points,normals,geoms=residual(q)
  if max(abs(r))<2e-10:break
  diff=np.array([(residual(q+e)[0]-r)/1e-5 for e in 1e-5*np.eye(m.nu)]).T
  dq=np.linalg.lstsq(diff,-r,rcond=1e-6)[0]
  q=np.clip(q+dq/max(1,np.linalg.norm(dq)/.12),*m.jnt_range[:m.nu].T)
  if np.linalg.norm(q-q0)>.45:return None
 else:return None
 if any(c.dist<0 for c in d.contact):return None
 A=[];J=[];dirs=[]
 for p,n,g in zip(points,normals,geoms):
  if abs(np.linalg.norm(n)-1)>.001:return None
  t=np.cross(n,np.eye(3)[np.argmin(abs(n))]);t/=np.linalg.norm(t);v=np.cross(n,t)
  jac=np.zeros((3,m.nv));mj.mj_jac(m,d,jac,None,p,m.geom_bodyid[g]);jac=jac[:,:m.nu];dirs.append(jac.T@n/4)
  for a in np.arange(8)*np.pi/4:
   b=n+o['mu']*(t*np.cos(a)+v*np.sin(a));A.append(np.r_[b,np.cross(p-d.xipos[-1],b)*40]);J.append(jac.T@b)
 B=np.array(J).T;bias=d.qfrc_bias[:m.nu];lim=m.actuator_forcerange[:,1];load=np.array([0,0,mg,0,0,0])
 sol=linprog(np.ones(len(A)),A_ub=np.vstack([B,-B]),b_ub=np.r_[lim-bias,lim+bias],A_eq=np.array(A).T,b_eq=load,method='highs')
 if not sol.success:return None
 err=np.max(abs(np.array(A).T@sol.x-load))
 if err>1e-7 or np.max(abs(B@sol.x+bias)-lim)>1e-7:return None
 return (start,ids,base,(q,np.array(dirs),k,2,1),1),np.linalg.norm(q-q0),err

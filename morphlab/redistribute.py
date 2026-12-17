from morphlab import feedback25 as fb
from morphlab.static25b import *
import copy,warnings
warnings.filterwarnings('ignore',message='Unrecognized options')
root=Path('results/palmtest');root.mkdir(exist_ok=True)
def solve(a,penalty):
 t=a['data'];n=a['name'];D=70 if n=='LH0020' else 50;m,d=model(n,'sphere',D)
 d.qpos[:25]=t['q'];d.qpos[25:28]=pos=t['center'];mj.mj_forward(m,d)
 active=t['active'];A=[];T=[];J=np.zeros((3,m.nv));cost=[];drive=[];dirs=[]
 for i,force in zip(active,t['force_N']):
  line=np.zeros(6);mj.mj_geomDistance(m,d,i,19,.2,line)
  u=pos-line[:3];u/=np.linalg.norm(u);p=pos-D/2000*u
  x=np.cross(u,np.eye(3)[np.argmin(abs(u))]);x/=np.linalg.norm(x);y=np.cross(u,x)
  mj.mj_jac(m,d,J,None,p,m.geom_bodyid[i]);dirs.append(u)
  if i%4==0 and i<16:
   v=J[:,i//4*5];vnorm=np.linalg.norm(v);s=force-u*np.dot(force,u)
   l=np.linalg.norm(s);axis=v/max(vnorm,1e-12)
   drive.append([i,vnorm*1000,abs(axis@u),l,abs(axis@s)/max(l,1e-12),np.linalg.norm((np.eye(3)-np.outer(axis,axis))@s),np.linalg.matrix_rank(J[:,:25],tol=1e-9),abs(v@s)])
  for j,v in enumerate([x,-x,y,-y,np.zeros(3)]):
   f=u+.55*v;A.append(np.r_[f,np.cross(p-pos,f)*100]);T.append(J[:,:25].T@f);cost.append(1+penalty*(i<16 and i%4==0 and j<4))
 F=np.array(A).T;T=np.array(T).T;E=np.repeat(np.eye(len(active)),5,axis=1)
 P=np.repeat([i<16 and i%4==0 for i in active],5);b=d.qfrc_bias[:25].copy();lim=m.actuator_forcerange[:25,1]
 res=linprog(cost,A_eq=F,b_eq=[0,0,.4905,0,0,0],A_ub=np.vstack([-E,E,-F[2]*P,T,-T]),b_ub=np.r_[np.full(len(active),-.051),np.full(len(active),2.5),-.051,lim-b,lim+b],method='highs',options={'threads':1})
 assert res.success
 w=res.x;assert max(abs(F@w-[0,0,.4905,0,0,0]))<1e-6
 def stats(f,r):
  f=np.array(f);p=P[::5];s=f-np.array(dirs)*np.array(r)[:,None]
  return [sum(np.linalg.norm(s[p],axis=1)),sum(s[p,2]),sum(f[p,2]),sum(f[~p,2]),sum(np.array(r)[~p]),sum(np.array(r)[p])]
 old=stats(t['force_N'],t['normal_N'])
 t.update(normal_N=(E@w).tolist(),force_N=(F[:3]*w).reshape(3,-1,5).sum(2).T.tolist(),torque=(T@w+b).tolist(),palm_N=float((P*F[2])@w))
 return drive,old+stats(t['force_N'],t['normal_N'])
if __name__=='__main__':
 data=[a for f in sorted(out.glob('L*.json')) for a in json.load(open(f)) if a['data']]
 assert len(data)==81
 for gain in [2,20]:
  fb.dst=root/str(gain);fb.dst.mkdir(exist_ok=True)
  z=copy.deepcopy(data)
  with Pool(20) as pool,open(fb.dst/'results.csv','w') as f,open(fb.dst/'targets.csv','w') as g,open(fb.dst/'drive.csv','w') as h:
   w=csv.writer(f);w.writerow('mode id name dx dz trial result500 result2000 hold_ms censored max_mm rot_deg depth_mm limit_deg peak_sum_N thumb_peak_N palm_peak_N tangential_mm last_ms'.split())
   u=csv.writer(g);u.writerow(['id']+[a+b for a in ['old_','new_'] for b in 'palm_tangent palm_tangent_z palm_z digits_z digits_fn palm_fn'.split()])
   v=csv.writer(h);v.writerow('id geom mm_rad normal_cos target_tangent_N tangent_cos residual_N rank torque_Nm'.split())
   for a in z:
    ID=f"{a['name']}_{a['dx']}_{a['dz']}_{a['trial']}";dr,st=solve(a,gain);u.writerow([ID,*st]);v.writerows([[ID,*r] for r in dr])
   json.dump(z,open(fb.dst/'plans.json','w'))
   for r in pool.imap(fb.run,[(a,'vecfast') for a in z]):w.writerow(r);f.flush()

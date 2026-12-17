from morphlab.static25b import *
dst=Path('results/palm25');dst.mkdir(exist_ok=True)
cols='time_ms support_N dx_mm dy_mm dz_mm shift_mm rot_deg index middle ring little thumb palm palm_up hand_z angle prox depth_mm tangential_mm_s qerr_deg qlimit_deg'.split()
def run(args):
 a,mode=args;n=a['name'];t=a['data'];ID=f"{n}_{a['dx']}_{a['dz']}_{a['trial']}"
 m,d=model(n,'sphere',70 if n=='LH0020' else 50)
 assert m.opt.timestep==.001 and m.nq==32 and m.body_mass[-1]==.05
 q=np.array(t['q']);p=np.array(t['center']);d.qpos[:25]=q;d.qpos[25:28]=p;mj.mj_forward(m,d)
 assert min([c.dist for c in d.contact]+[0])>=0
 bias=d.qfrc_bias[:25].copy();delta=np.array(t['torque'])-bias
 A=[];force=np.zeros(6);J=np.empty((3,m.nv));L=J.copy()
 target=np.zeros((19,3));norm=np.zeros((19,3));jac=np.zeros((19,3,25));N=np.zeros(19)
 for i,r,f in zip(t['active'],t['normal_N'],t['force_N']):
  target[i]=f;N[i]=r;c=next(c for c in d.contact if set(c.geom)=={i,19})
  norm[i]=c.frame[:3]*(1 if c.geom[0]==i else -1)
  mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[i]);jac[i]=J[:,:25]
 offset=np.zeros(25);filtered=np.zeros(25);pg=[0,4,8,12]
 for k in range(-300,2001):
  v=min(1.,(k+300)/300);d.xfrc_applied[-1,2]=.4905*(1-v)
  d.ctrl[:]=q+(bias+delta*v+offset)/4
  mj.mj_forward(m,d)
  normalZ=0.;actual=np.zeros((19,3));fn=np.zeros(19)
  F=np.zeros(6);up=total=peak=speed=0.;aa=[];bb=[];prox=False
  for j,c in enumerate(d.contact):
   peak=max(peak,-1000*c.dist)
   if 19 not in c.geom or c.efc_address<0:continue
   mj.mj_contactForce(m,d,j,force)
   if force[0]<=0:continue
   g=min(c.geom);idx=5 if g<16 and g%4==0 else g//4
   F[idx]+=force[0];sign=1 if c.geom[1]==19 else -1
   R=c.frame.reshape(3,3);fz=sign*(force[:3]@R)[2];total+=fz
   actual[g]+=sign*(force[:3]@R);fn[g]+=force[0]
   if idx==5:up+=fz;normalZ+=sign*force[0]*R[0,2]
   elif force[0]>.001:
    (aa if idx==4 else bb).append(sign*R[0]);prox|=idx<4 and g%4!=3
   mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[g]);mj.mj_jac(m,d,L,None,c.pos,m.geom_bodyid[19])
   speed+=force[0]*np.linalg.norm(R[1:]@((L-J)@d.qvel))*1000
  ang=np.degrees(np.arccos(np.clip(min(x@y for x in aa for y in bb),-1,1))) if aa and bb else 0.
  u=d.qpos[:25];mm=1000*(d.qpos[25:28]-p);dist=np.linalg.norm(mm)
  A.append([k,d.xfrc_applied[-1,2],*mm,dist,np.degrees(2*np.arccos(min(1,abs(d.qpos[28])))),*F,up,total,ang,prox,peak,speed/max(F.sum(),1e-12),np.degrees(max(abs(u-q))),np.degrees(max(0,max(u-m.jnt_range[:25,1]),max(m.jnt_range[:25,0]-u)))])
  A[-1].extend([*(actual[pg,2]),*fn[pg],np.max(abs(offset)),normalZ,up-normalZ])
  if mode!='ramp':
   e=target*v-actual if mode.startswith('vec') else norm*(v*N-fn)[:,None]
   err=np.einsum('ijk,ij->k',jac,e)
   filtered+=.12*(err-filtered)
   gain=.015 if mode.endswith('fast') else .004
   offset=np.clip(.999*offset+gain*filtered,-.06,.06)
  if dist>15 or k==2000:break
  mj.mj_step(m,d)
 A=np.array(A);assert np.isfinite(A).all()
 np.savez_compressed(dst/f'{mode}_{ID}.npz',a=A,columns=cols+' palm0_z palm4_z palm8_z palm12_z palm0_fn palm4_fn palm8_fn palm12_fn offset_Nm palm_normal_z palm_tangent_z'.split())
 def at(s):
  B=A[A[:,0]<=s];W=B[B[:,0]>s-100]
  if len(W)<100 or B[:,5].max()>10:return 'drop'
  if B[:,17].max()>.8:return 'depth'
  if W[:,11].min()<=.01:return 'thumb'
  if (W[:,7:11]>.01).sum(1).min()<2:return 'digits'
  if min(W[:,15])<100 or sum(W[:,16])<90:return 'wrap'
  if min(W[:,12])<.05:return 'palm'
  if min(W[:,13])<=0 or W[:,13].mean()<.05:return 'support'
  return 'ok'
 fail=A[A[:,5]>10,0];hold=max(0,fail[0]) if len(fail) else 2000
 return [mode,ID,n,a['dx'],a['dz'],a['trial'],at(500),at(2000),hold,int(not len(fail)),A[:,5].max(),A[:,6].max(),A[:,17].max(),A[:,20].max(),A[:,7:13].sum(1).max(),A[:,11].max(),A[:,12].max(),A[:,18].sum()/1000,A[-1,0]]
if __name__=='__main__':
 data=[a for f in sorted(out.glob('L*.json')) for a in json.load(open(f)) if a['data']]
 assert len(data)==81
 with Pool(20) as pool,open(dst/'results.csv','w') as z:
  w=csv.writer(z);w.writerow('mode id name dx dz trial result500 result2000 hold_ms censored max_mm rot_deg depth_mm limit_deg peak_sum_N thumb_peak_N palm_peak_N tangential_mm last_ms'.split())
  for r in pool.imap(run,[(a,mode) for mode in ['ramp','vecfast'] for a in data]):w.writerow(r);z.flush()

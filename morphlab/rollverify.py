from morphlab.rolling import *
def audit():
 summary=[]
 with open(out/'contacts.csv','w') as f:
  w=csv.writer(f);w.writerow('hand ms angle_deg x_mm y_mm z_mm thumb_N index_N middle_N ring_N little_N palm_N total_N peak_mm support_zones thumb_tip_N index_tip_N middle_tip_N weighted_slip_mm_s'.split())
  for i,case in enumerate(cases):
   n=case[0];m,d,*_=setup(*case);ref=d.qpos[25:].copy();normal=Rotation.from_quat(np.roll(ref[3:],-1)).as_matrix()[:,2]
   choices=[]
   for line in open(out/'extend.log'):
    ci,s,code,*rest=line.split()
    if int(ci)!=i:continue
    a=np.load(out/f'more{i}_{s}.npy');r=evaluate(case,code,a,ref,normal)
    if r['stable'] and r['return_swap']:choices.append((r['tilt'],code,a))
   ang,code,a=max(choices,key=lambda z:z[0]);tr=[];J=np.zeros((3,m.nv));K=J.copy();force=np.zeros(6)
   for t,b in enumerate(a):
    d.ctrl[:]=b[53:];mj.mj_step(m,d);F,p=contact(m,d);tr.append([*d.qpos,*F,p,*d.ctrl])
    R=Rotation.from_quat(np.roll(d.qpos[28:],-1)).as_matrix()
    angle=np.degrees(np.arccos(np.clip(normal@R[:,2],-1,1)))
    zones=[sum(F[16:19])]+[sum(F[4*j+1:4*j+4]) for j in range(4)]+[sum(F[[0,4,8,12]])]
    slip=0
    for h,c in enumerate(d.contact):
     if c.dist>=0 or 19 not in c.geom:continue
     mj.mj_contactForce(m,d,h,force)
     mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[c.geom[0]]);mj.mj_jac(m,d,K,None,c.pos,m.geom_bodyid[c.geom[1]])
     slip+=np.linalg.norm(c.frame.reshape(3,3)[1:]@((J-K)@d.qvel))*force[0]*1000
    w.writerow([n,t+1,angle,*d.qpos[25:28]*1000,*zones,sum(zones),p,sum(v>.01 for v in zones),*F[[18,3,7]],slip/sum(zones) if sum(zones)>.01 else ''])
   tr=np.array(tr);r=evaluate(case,code,tr,ref,normal);r['replay_error']=abs(a-tr).max()
   r['first_swap']=int(all(tr[380:480,39]>.01) and all(tr[380:480,50]>.01) and all(tr[380:480,33:36].sum(1)<=.01) and max([len(list(g)) for k,g in groupby((tr[:380,[35,39,50]]>.01).all(1)) if k]+[0])>=30)
   np.save(out/(n+'_best'),tr);summary.append(r);print(n,code,r['tilt'],r['gap'],r['peak'],r['drift'],r['rotDrift'],r['replay_error'],r['first_swap'],r['return_swap'])
 with open(out/'summary.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
if __name__=='__main__':audit()

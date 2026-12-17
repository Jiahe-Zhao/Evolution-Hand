from morphlab.phase72 import *
from morphlab.gridaudit import extra
dest=folder/'phaseB'
rows=[]
with open(dest/'contacts.csv','w') as f:
 w=csv.writer(f);w.writerow('name arm ms angle_deg total_N thumb_N index_N middle_N palm_N loss_ms peak_mm zones'.split())
 for n in subjects:
  case=(n,5,-2)
  for arm,p in [('original',root),('A',out),('B',dest)]:
   a=np.load(p/(n+'.npy'));m,d,*_=setup(*case);tr=[]
   for v in a:
    d.ctrl[:]=v[53:];mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
   z=np.array(tr);r=measure(case,arm,z);r.update(extra(z));r['replay_error']=abs(a-z).max()
   assert r['replay_error']<1e-7 and r['return_swap'] and r['stable']
   assert min(z[380:480,39])>.01 and min(z[380:480,50])>.01 and max(z[380:480,33:36].sum(1))<=.01
   assert max(len(list(g)) for k,g in groupby((a[:380,[35,39,50]]>.01).all(1)) if k)>=30
   forces=z[:,32:51];total=forces.sum(1);loss=np.cumsum(total<.01)
   angles=np.degrees(np.arccos(np.clip(Rotation.from_quat(np.roll(z[:,28:32],-1,axis=1)).as_matrix()[:,:,2]@init(case)[-1],-1,1)))
   for j,F in enumerate(forces):
    zones=[sum(F[16:])]+[sum(F[l*4+1:l*4+4]) for l in range(4)]+[sum(F[[0,4,8,12]])]
    w.writerow([n,arm,j+1,angles[j],total[j],*zones[:3],zones[-1],loss[j],z[j,52],sum(v>.01 for v in zones)])
   r.update(early_peak=total[:2340].max(),late_peak=total[2340:].max(),early_loss=loss[2339],late_loss=loss[-1]-loss[2339],peak_ms=total.argmax()+1)
   rows.append(r);print(n,arm,*[round(r[k],3) for k in 'tilt peak_N early_peak late_peak loss_ms loss_pct dual_gap_pct ms peak gap drift rotDrift maxshift p99_N'.split()])
with open(dest/'audit.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

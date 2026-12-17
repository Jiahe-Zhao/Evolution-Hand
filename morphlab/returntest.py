import morphlab.cross as c
from morphlab.cross import D,copy,np,csv,out,Pool,mj
def run(arg):
 n,p,k,i,expected=arg;c.hand=n;c.policy=p
 m,d,gs=D.prep((n,k))
 pitch,roll=[(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)][i]
 a,e=D.run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
 assert D.record(n,'in',k,i,a,d.qpos[25:],540,save=False)['passed']
 rows=[]
 for mode in ['base','flat','push']+(['spread'] if p=='29a' else []):
  for level in ([0] if mode=='base' else [1,2,3]):
   b=copy.copy(e);tr=[];arch=np.arange(0,20,5);actual=[]
   for s in range(540):
    b.ctrl[:]=a[max(0,339-s),53:]
    t=min(1,s/240);w=t*t*(3-2*t)*level
    if mode=='flat':b.ctrl[arch]*=1-w/3
    if mode=='push':
     J=D.vecs(m,b,[18])[0][1]
     off=J.T@np.linalg.solve(J@J.T+np.eye(3)*.000025,[.002*w,0,0])
     b.ctrl[20:]=np.clip(b.ctrl[20:]+np.clip(off,-.15,.15),*m.jnt_range[20:25].T)
    if mode=='spread':
     b.sync();x=b.d;b.a+=.12*(-x.qfrc_constraint[b.j]-b.a)
     x.ctrl[25:]=np.clip(.75*b.a,-.06,.06)/4+w*np.deg2rad([2,2/3,-2/3,-2])
     mj.mj_step(b.M,x);b.qpos[:]=x.qpos[b.u];b.qvel[:]=x.qvel[b.v]
    else:c.adapter.mj_step(m,b)
    F,peak=D.contact(m,b);tr.append([*b.qpos,*F,peak,*b.ctrl])
    actual.append([np.linalg.norm(b.geom_xpos[0]-b.geom_xpos[12])*1000,np.mean(abs(b.qpos[arch]))*57.296,b.geom_xpos[18,0]*1000])
    if peak>.8:break
   r=D.record(n,'out',k,str(i)+'r',np.array(tr),e.qpos[25:],540,save=False)
   if not level:assert abs(float(expected)-r['dx'])<1e-5
   rows.append(dict(policy=p,mode=mode,level=level,**r,**dict(zip(['width','arch','thumbX'],np.mean(actual[-100:],0)))))
 return rows
if __name__=='__main__':
 jobs=[(r['name'],r['policy'],int(r['trial']),int(r['code'][0]),r['dx']) for r in csv.DictReader(open(out/'balanced.csv')) if r['policy'] in ['25','29a'] and r['task']=='out' and r['code'].endswith('r')]
 with Pool(20) as pool,open(out/'returntest.csv','w') as f:
  w=None
  for rs in pool.imap(run,jobs):
   if not w:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader()
   w.writerows(rs);f.flush()

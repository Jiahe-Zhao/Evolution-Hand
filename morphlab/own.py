from morphlab.p2ik import *
import csv,json
def run(case):
 n,i=case;m,d,lift,gs,ids,vs=setup(n,i);size=np.array([v.max(0) for v in vs]);w=np.zeros(6)
 old=np.load('results/morphlab/audit.npz')['q']
 tasks=[('old',k,old[k]) for k,f in json.load(open(f'results/p2native/{n}.json')) if f==i]
 tasks += [('ik',k,q) for k,q in enumerate(np.load(out/f'{n}_{i}r.npy')[:,1:])]
 for src in [n]:
  for k,q in enumerate(np.load(out/f'{src}_{i}r.npy')[:,1:]):
   for delay in [0,.22,-.22]:
    if src==n and not delay:continue
    tasks.append((src+'_'+str(delay),k,np.clip(q,*m.jnt_range[:32].T)))
 rows=[];best=(-1,)
 for mode,k,q in tasks:
  mj.mj_resetData(m,d);d.qpos[:3]=lift;peak=ext=0;trace=[]
  for s in range(650):
   t=min(1,s/450);d.ctrl[:]=q*((3-2*t)*t*t);d.ctrl[:3]=lift; 
   if '_' in mode:
    delay=float(mode.split('_')[1]);u=np.clip((s/450-abs(delay))/(1-abs(delay)),0,1);sl=slice(26,31) if delay>0 else slice(6,26);d.ctrl[sl]=q[sl]*(3-2*u)*u*u
   mj.mj_step(m,d);f=p=0.
   for j,c in enumerate(d.contact):
    if c.dist>0:continue
    if min(c.geom)<6 or max(c.geom)>=25:
     if any(6<=g<25 for g in c.geom):ext=1
     continue
    peak=max(peak,-1000*c.dist)
    if set(c.geom)!=set(gs):continue
    mj.mj_contactForce(m,d,j,w);f+=w[0]
    r=d.xmat[ids].reshape(2,3,3)
    uv=np.einsum('bi,bij->bj',(c.pos-d.xpos[ids])*1000,r)/size
    dot=(r[:,:,1]@c.frame[:3])*np.where(c.geom[0]==gs,[1.],[-1.])
    if (uv[:,1]>.3).all() and (uv[:,2]>.2).all() and (abs(uv[:,0])<.8).all() and min(dot)>.3:p+=w[0]
   trace.append([f,p,peak,*d.qpos[:32]])
  a=np.array(trace);lo=a[-100:,1].min();ok=int(lo>.01 and peak<=.8 and not ext)
  rows.append([n,i,mode,k,peak,ext,a[-100:,0].min(),lo,a[-100:,1].mean(),ok])
  rank=(ok,int(peak<=.8 and not ext),lo,a[-100:,0].mean(),-peak)
  if (mode=='ik' or mode.startswith(n)) and (ok,int(mode=='ik'),*rank)>best:
   best=(ok,int(mode=='ik'),*rank);np.save(out/f'{n}_{i}own.npy',a);winner=rows[-1]
 print(winner,flush=True);return rows
if __name__=='__main__':
 with Pool(12) as pool,open(out/'own.csv','w') as f:
  w=csv.writer(f);w.writerow('hand finger mode trial peak_mm external distal_min_N pad_min_N pad_mean_N pass'.split())
  for rows in pool.map(run,cases):w.writerows(rows)

from morphlab.static25b import *
def test(a):
 n=a['name'];t=a['data'];ID=f"{n}_{a['dx']}_{a['dz']}_{a['trial']}"
 m,d=model(n,'sphere',70 if n=='LH0020' else 50);m.opt.timestep=.00025;Q=np.r_[t['q'],t['center'],1,0,0,0];d.qpos[:]=Q;mj.mj_forward(m,d)
 i=max([i for i in t['active'] if i<16 and i%4==0],key=lambda i:t['normal_N'][t['active'].index(i)])
 c=next(c for c in d.contact if set(c.geom)=={i,19});u=c.frame[:3]*(1 if c.geom[0]==i else -1);f=t['force_N'][t['active'].index(i)];v=f-u*np.dot(u,f);req=np.linalg.norm(v);v/=req
 j=i//4*5;rows=[];F=np.zeros(6)
 for sign in [0,1,-1]:
  mj.mj_resetData(m,d);d.qpos[:]=Q;A=[]
  for k in range(1400):
   x=d.qpos[j];s=d.qvel[j];d.qpos[:]=Q;d.qvel[:]=0;d.qpos[j]=x;d.qvel[j]=s
   d.ctrl[:]=Q[:25]+np.array(t['torque'])/4
   d.ctrl[j]+=sign*.002*np.clip((k-600)/400,0,1)
   mj.mj_step(m,d);fn=ft=0
   for l,c in enumerate(d.contact):
    if set(c.geom)=={i,19}:
     mj.mj_contactForce(m,d,l,F);fn+=F[0];ft+=(F[1:3]@c.frame.reshape(3,3)[1:])@v*(1 if c.geom[0]==i else -1)
   A.append([fn,ft,x-Q[j]])
  y=np.array(A)
  rows.append([ID,i,sign,t['normal_N'][t['active'].index(i)],req,*y[-200:].mean(0),y[600:,1].max(),y[600:,0].min()])
 return rows
if __name__=='__main__':
 data=[a for f in sorted(out.glob('L*.json')) for a in json.load(open(f)) if a['data']]
 with Pool(20) as pool,open('results/palmtest/fine.csv','w') as f:
  w=csv.writer(f);w.writerow('id geom sign target_N target_T measured_N measured_T move_rad peak_T min_N'.split())
  for r in pool.imap(test,data):w.writerows(r)

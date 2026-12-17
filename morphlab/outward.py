from morphlab.handbench import *
def outjob(r):
 n,k,i=r['name'],int(r['trial']),int(r['code']);m,_=__import__('morphlab.pre2',fromlist=['get']).get(n)
 a=np.load(out/f'{n}_in_{k}_{i}.npy');d=mj.MjData(m);d.qpos[:]=a[-1,:32];d.qvel[:25]=(a[-1,:25]-a[-2,:25])*1000;d.qvel[25:28]=(a[-1,25:28]-a[-2,25:28])*1000;d.ctrl[:]=a[-1,53:];mj.mj_forward(m,d)
 gs=[18,3]+([7] if k%2 else [])
 for j,(pitch,roll) in enumerate([(0,0),(.005,0),(-.005,.5),(0,-.6),(.008,.75)]):
  b,e=run(m,d,gs,np.array([0,0,roll]),np.array([.016,.007,pitch]),320)
  row=record(n,'out',k,i,b,d.qpos[25:],520,save=False)
  if row['passed']:return n,k,i,j,row['dx']
if __name__=='__main__':
 with Pool(22) as pool:
  for r in pool.imap(outjob,[r for r in read(out/'pilot.csv') if r['task']=='in' and int(r['passed'])]):
   if r:print(*r,flush=True)

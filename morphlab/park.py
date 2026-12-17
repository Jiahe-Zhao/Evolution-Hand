from morphlab.t6inner import *
def trial(n):
 m,d,*_=setup(n,0);rows=[]
 for sweep in [-.68,-.5]:
  for arch in [-.15,0,.35,.7]:
   for axial in [0,1,-1]:
    for flex in [0,.8]:
     mj.mj_resetData(m,d);q=np.zeros(30);q[25:]=[sweep,arch,axial,flex,0]
     for a in range(0,20,5):q[a+2:a+5]=[1.1,1.35,.8775]
     peak=cnt=0;trace=[]
     for s in range(800):
      d.ctrl[:20]=q[:20]*min(s/550,1);d.ctrl[25:]=q[25:]*min(s/200,1);mj.mj_step(m,d);hit=False
      for c in d.contact:
       if c.dist>=0:continue
       peak=max(peak,-1000*c.dist)
       if any(m.geom(g).name.startswith('ulnar') for g in c.geom):hit=True
      cnt+=hit;trace.append(d.qpos.copy())
     rows.append([n,sweep,arch,axial,flex,cnt,peak])
     if cnt==0 and peak<=.8:np.save(out/f'{n}_park.npy',trace)
 return rows
if __name__=='__main__':
 with Pool(10) as pool,open(out/'park.csv','w') as f:
  w=csv.writer(f);w.writerow('name sweep arch axial flex ms peak'.split())
  for rows in pool.map(trial,list(positions)):w.writerows(rows);print(min(rows,key=lambda r:r[-2]))

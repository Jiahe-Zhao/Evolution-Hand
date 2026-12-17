from morphlab.dex import *
from morphlab.dex import out
def control(r):
 n,t,k,c=r['name'],r['task'],int(r['trial']),r['code']
 if t in ['in','out']:
  m,d,gs=prep((n,k))
  if t=='out':
   pitch,roll=[(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)][int(c[0])]
   a,d=run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
 elif t=='flip':
  m,d,gs=start(n,c[:3],k);v=np.random.default_rng(int(c[3:])).normal(size=3);v[2]*=2;v/=np.linalg.norm(v)
  a,d=run(m,d,gs,v*1.25,np.zeros(3),370,70)
 else:m,d,gs=start(n,'tripod' if t=='swap' else 'tip',k)
 T=int(r['ms']);ref=d.qpos[25:].copy();tr=[]
 for s in range(T):
  mj.mj_step(m,d);F,peak=contact(m,d);tr.append([*d.qpos,*F,peak,*d.ctrl])
  if peak>.8 or F.sum()<.01 and np.linalg.norm(d.qpos[25:28]-ref[:3])>.09:break
 a=np.array(tr);extra=True
 if t=='swap':
  b,o,e=transfer(a,1 if int(c)<3 else 2);extra=b==80 and o>=30 and e==100
 return record(n,t,k,c,a,ref,T,extra,False)
if __name__=='__main__':
 rs=read(out/'pilot.csv')+read(out/'extra.csv');win=[r for r in rs if r['passed']=='1']
 with Pool(22) as pool,open(out/'null.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=win[0].keys());w.writeheader()
  for row in pool.imap(control,win,chunksize=2):w.writerow(row);f.flush()

from morphlab.lencontrol import *
exec(s.replace('sum()<3','sum()<2'),vars(W))
plan0=P.plan
def retry(n,mode,k,old):
 m,_=P.get(n);d=P.mj.MjData(m)
 for offset in (0,500):
  ans=plan0(n,mode,k+offset,old);d.qpos[:]=ans[0];P.mj.mj_forward(m,d)
  if not any(c.dist<0 or (offset==0 and 19 in c.geom and min(c.geom) not in ans[2]) for c in d.contact) and offset:break
  if not offset:
   for g in (16,17,3,1):
    if P.mj.mj_geomDistance(m,d,g,19,.02,None)<.0006:break
   else:
    if not any(c.dist<0 for c in d.contact):return ans
 return ans
P.plan=retry
if __name__=='__main__':
 root=Path('results/length')
 ns=['L'+n+i for n in ['H00','S034','S105'] for i in ['01','21','00','20']]
 with Pool(22) as pool:
  with open(root/'retry.csv','w') as f:
   w=csv.writer(f);w.writerow('name mode trial passed reason peak slip extra valid_ms minN'.split());w.writerows(pool.imap(P.run,[(n,'side',k) for n in ns for k in [*range(12),*range(100,112)]]))
  with open(root/'guard.csv','w') as f:
   w=csv.writer(f);w.writerow(['policy',*W.header]);w.writerows(pool.imap(job,[((n,h,D,k),v) for n in ns for (h,D),codes in W.bank.items() for k in codes.split() for v in [.003]],chunksize=2))

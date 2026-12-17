from morphlab import close25 as a
from morphlab.close25 import *
s=inspect.getsource(simulate).replace('80 if mode','190 if mode').replace('340','390').replace('s-110','s-205').replace('-.00035,.001)','-.00035,.0035 if g==7 and s<190 else .001)').replace('np.clip(delta,-.04,.04)','np.clip(delta,-.085,.085) if False else np.clip(delta,-lim,lim)').replace('    b.ctrl[sl]=','    lim=.085 if g==7 and s<190 else .04\n    b.ctrl[sl]=').replace('np.clip(delta,-.085,.085) if False else ','')
s=s.replace("mode in ['pre','handoff']","mode in ['pre','handoff','wait']").replace("mode=='index'","mode in ['index','wait']")
exec(s,vars(a))
exec(inspect.getsource(test).replace('pre80','pre190').replace('>=80','>=190').replace('60:80','170:190'),vars(a))
a.modes=['wait','handoff']
if __name__=='__main__':
 for phase in ['new','old']:
  jobs=[(r['name'],r['policy'],int(r['diam']),int(r['k']),[int(r['i'])]) for r in csv.DictReader(open(out/(phase+'cases.csv'))) if int(r['inside'])]
  with Pool(20) as pool,open(out/(phase+'reach.csv'),'w') as f:
   w=None
   for _,rs in pool.imap_unordered(a.test,jobs):
    assert len(rs)==6
    if w is None:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader()
    w.writerows(rs);f.flush()

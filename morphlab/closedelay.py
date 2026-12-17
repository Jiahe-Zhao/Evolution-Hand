from morphlab import close25 as a
from morphlab.close25 import *
src=inspect.getsource(simulate).replace("['pre','handoff']","['pre','handoff','wait']").replace("mode=='index'","mode in ['index','wait']")
exec(src,vars(a))
a.modes=['wait']
if __name__=='__main__':
 for phase in ['new','old']:
  jobs=[(r['name'],r['policy'],int(r['diam']),int(r['k']),[int(r['i'])]) for r in csv.DictReader(open(out/(phase+'cases.csv'))) if int(r['inside'])]
  with Pool(22) as pool,open(out/(phase+'wait.csv'),'w') as f:
   w=None
   for _,rs in pool.imap_unordered(test,jobs):
    assert len(rs)==3
    if w is None:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader()
    w.writerows(rs);f.flush()

from morphlab import cross as c,crossik as k
from pathlib import Path
ns=['CloseV'+str(i) for i in range(4)]
k.K.out=k.R.out=c.out=Path('results/p2close')
if __name__=='__main__':
 with c.Pool(16) as pool:pool.map(k.job,[(n,i) for n in ns for i in range(4)])
 for task,ix in [('opp',range(4)),('pinch',c.P.modes),('ind',c.I.jobs),('force',c.F.tasks)]:
  c.batch(task,[(n,p,task,j) for n in ns for p in ['25','29a'] for j in ix]);print('done',task,flush=True)

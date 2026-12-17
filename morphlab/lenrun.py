from morphlab import pinch as P,palmneutral as W
from multiprocessing import Pool
from pathlib import Path
import csv,time,inspect
out=Path('results/length');out.mkdir(exist_ok=True)
P.hands=W.hands=[]
exec(inspect.getsource(P.run).replace('def run(','def fixed(').replace('plan(*arg,old)','plan(n[1:-2] if n.startswith("L") else n,mode,k,old)'),vars(P))
def dual(arg):return P.run(arg),P.fixed(arg)
if __name__=='__main__':
 with Pool(20) as pool,open(out/'pinch.csv','w') as f,open(out/'wrap.csv','w') as z:
  w=csv.writer(f);v=csv.writer(z);w.writerow('control name mode trial passed reason peak slip extra valid_ms minN'.split());v.writerow(W.header)
  for n in ['H00','S034','S105']:
   for suffix in ['ref']+[str(i)+str(j) for i in range(3) for j in range(3)]:
    h=n if suffix=='ref' else 'L'+n+suffix
    if h!=n:
     for _ in range(120):
      if Path('results/stress128',h,'report.json').exists():break
      time.sleep(1)
     P.build(h)
    for a,b in pool.imap(dual,[(h,m,k) for m in P.modes for k in [*range(12),*range(100,112)]]):
     w.writerow(['adapt',*a]);w.writerow(['fixed',*b])
    v.writerows(pool.imap(W.test,[(h,s,D,k) for (s,D),codes in W.bank.items() for k in codes.split()]))
    f.flush();z.flush();print(h,flush=True)

from morphlab.arch25 import *
from morphlab.redistribute import solve
if __name__=='__main__':
 plans=[a for f in sorted(Path('results/static25').glob('L*.json')) for a in json.load(open(f)) if a['data']]
 assert len(plans)==77
 dst=Path('results/arch25/repeat');dst.mkdir(exist_ok=True)
 run.__globals__['dst']=dst
 with Pool(20) as pool,open(dst/'repeat.csv','w') as z:
  for a in plans:solve(a,20)
  w=csv.writer(z);w.writerow(next(csv.reader(open(dst.parent/'results.csv'))))
  for r in pool.imap(run,[(a,mode) for mode in ['base','side','4'] for a in plans]):w.writerow(r);z.flush()

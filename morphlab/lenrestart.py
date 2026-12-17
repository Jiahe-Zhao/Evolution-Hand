from morphlab.lencontrol import *
from morphlab import pinch as P
if __name__=='__main__':
 root=Path('results/length')
 rows=[r for r in csv.DictReader(open(root/'side.csv')) if r['bias']=='0.8' and r['reason']=='init']
 with Pool(20) as pool,open(root/'restart.csv','w') as f:
  w=csv.writer(f);w.writerow('name mode trial passed reason peak slip extra valid_ms minN'.split())
  for r in pool.imap(P.run,[(r['name'],'side',int(r['trial'])+500) for r in rows]):
   r[2]-=500;w.writerow(r)

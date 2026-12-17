from morphlab import p2ik,refine,own
from morphlab.p2ik import *
import csv
folder=Path('results/rank90');folder.mkdir(exist_ok=True)
p2ik.out=refine.out=own.out=folder
def work(c):
 n,i=c
 p2ik.solve(c);refine.plan(c)
 rows=own.run(c)
 with open(folder/f'{n}_{i}.csv','w') as f:csv.writer(f).writerows(rows)
 return rows
if __name__=='__main__':
 names=[r['name'] for r in csv.DictReader(open('results/p2native/paths.csv'))]
 assert len(set(names))==91
 with Pool(22) as pool,open(folder/'trials.csv','w') as f:
  w=csv.writer(f);w.writerow('hand finger mode trial peak_mm external distal_min_N pad_min_N pad_mean_N pass'.split())
  for rows in pool.imap(work,[(n,i) for n in names for i in range(4)]):w.writerows(rows);f.flush()

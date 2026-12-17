from morphlab.palmbatch import *
if __name__=='__main__':
 ns=[r['name'] for r in csv.DictReader(open('results/p2native/paths.csv')) if r['name']!='H00']
 assert len(set(ns))==90
 with Pool(22) as pool:
  pool.map(build,[n for n in ns if n not in hands])
  run(pool,ns,'batch.csv')

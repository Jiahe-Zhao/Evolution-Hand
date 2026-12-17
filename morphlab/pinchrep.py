from morphlab.pinch import *
if __name__=='__main__':
 ns=[r['name'] for r in csv.DictReader(open('results/p2native/paths.csv'))]
 with Pool(22) as pool,open(dest/'repeat.csv','w') as f:
  w=csv.writer(f);w.writerow('name mode trial passed reason peak slip extra valid_ms minN'.split())
  for row in pool.imap(run,[(n,h,k) for n in ns for h in modes for k in range(100,112)],chunksize=2):w.writerow(row);f.flush()

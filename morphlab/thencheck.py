from morphlab.thenar import *
if __name__=='__main__':
 rows=list(csv.reader(open(out/'curl.csv')))[1:]
 with Pool(20) as pool:
  rows+=pool.map(make,[(x,z,a,r) for x in [-4,2,8] for z in [40,44,48] for a in [0,12,24] for r in [45,65]])
  with open(out/'all.csv','w') as f:csv.writer(f).writerows(rows)
  ns=[r[0] for r in rows if int(r[2])==0 and float(r[4])<=.8]
  with open(out/'ik.csv','w') as f:
   for rs in pool.imap(p.worker,[(n,i) for n in ns for i in range(4)]):
    csv.writer(f).writerows(rs);f.flush()

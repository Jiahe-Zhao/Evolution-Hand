from morphlab.load90 import *
def proof(job):
 arg,missing=job;m,d,pos,peak=prepare(arg)
 return [[*arg,*branch(m,d,pos,peak,mode,L)[0]] for mode,L in missing]
def key(r):return r['hand'],r['shape'],int(r['mm']),r['code']
if __name__=='__main__':
 import time
 while True:
  data=read(out/'loads.csv')
  if len(set(key(r)[:3] for r in data))==len(jobs):break
  time.sleep(5)
 ok=[key(r) for r in data if r['mode']=='control' and r['reason']=='ok']
 present={(key(r),r['mode'],float(r['level'])) for r in data}
 tasks=[(k,[(mode,L) for mode in modes[1:] for L in [.25,.5] if (k,mode,L) not in present]) for k in ok]
 with Pool(20) as pool,open(out/'proof.csv','w') as f:
  w=csv.writer(f);w.writerow(data[0].keys())
  for a in pool.imap(proof,[t for t in tasks if t[1]]):w.writerows(a);f.flush()

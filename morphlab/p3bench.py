import sys,json,csv
from pathlib import Path
from multiprocessing import Pool
from morphlab import cross as c,crossik as k,close25 as a,loadtest as L,palmneutral as W
root=Path('results/p3')
tag=sys.argv[1];out=root/tag;out.mkdir(exist_ok=True)
ns=['H00','S034'] if tag=='B' else [r['name'] for r in json.load(open(root/(tag+'pick.json')))]
k.K.out=k.R.out=c.out=out
a.modes=['index']
W.hands=[]
def group(label,func,jobs,pool):
 with open(out/(label+'.csv'),'w') as f:
  w=None
  for rows in pool.imap(func,jobs):
   for r in rows:
    if w is None:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
    w.writerow(r)
  f.flush()
 print('done',label,len(jobs),flush=True)
def pinch(arg):
 return [dict(zip('name mode trial passed reason peak slip extra valid_ms minN'.split(),c.P.run(arg)))]
def wrap(arg):
 return [dict(zip(W.header,W.test(arg)))]
def load(arg):
 m,d,pos,peak=L.prepare(arg);z=[]
 for task in ['control','weight','shear+','shear-','twist+','twist-','offset+','offset-']:
  r,_=L.branch(m,d,pos,peak,task,0 if task=='control' else .25)
  z.append(dict(zip('name shape mm trial mode level reason ms peak slip shift angle drift rot digits thumb palm'.split(),[*arg,*r])))
 return z
def inside(arg):
 cs,rs=a.test(arg)
 for q in cs:q['passed']=int(any(r['passed'] and q['i']==r['i'] for r in rs))
 return cs
def native(arg):return c.job(arg)
def pinjob(arg):
 c.hand=arg[0];c.policy='25';return pinch(arg)
if __name__=='__main__':
 with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 10) as pool:
  pool.map(k.job,[(n,i) for n in ns for i in range(4)])
  for task,ix in [('opp',range(4)),('ind',c.I.jobs),('force',c.F.tasks)]:
   group(task,native,[(n,'25',task,j) for n in ns for j in ix],pool)
  group('pinch',pinjob,[(n,h,i) for n in ns for h in c.P.modes for i in range(710,722)],pool)
  avoid=[('sphere',50,'f16'),('sphere',70,'f13'),('cylinder',50,'r26')]
  group('wrap',wrap,[(n,h,D,b) for n in ns for (h,D),codes in W.bank.items() for b in [t for t in codes.split() if (h,D,t) not in avoid][:9]],pool)
  chosen={}
  for r in csv.DictReader(open(out/'wrap.csv')):
   if int(r['passed']):
    key=(r['name'],r['shape'],int(r['mm']));z=(int(r['palmMs']),-float(r['slip']),r['trial'])
    if key not in chosen or z>chosen[key]:chosen[key]=z
  group('load',load,[(*u,s[-1]) for u,s in chosen.items()],pool)
  group('inhand',inside,[(n,'25',D,i,list(range(5))) for n in ns for D in [46,50,54] for i in range(580,592)],pool)

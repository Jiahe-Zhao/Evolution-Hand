from morphlab.lencontrol import *
import itertools
root=Path('results/length')
src=s.replace('sum()<3','sum()<2').replace(';pos=place',''';x+=dx;z+=dz
 for i in range(4):
  sl=slice(i*5+2,i*5+5)
  d.qpos[sl]=np.clip(np.array([.55,1,.65])*bend,*m.jnt_range[sl].T)
 pos=place''').replace('  trace.append','''  if 680<=s<720:log.append([sum(F[:4]>.01),F[4],F[5],sum(F[:4]>.1)])
  trace.append''')
exec(src,vars(W))
def work(arg):
 k,x,z,b=arg;W.dx=x;W.dz=z;W.bend=b;W.policy=.003;W.log=[]
 r=W.test(k);a=W.np.array(W.log)
 return [*r,x,z,b,*([*a[:20].mean(0),*a[20:].mean(0),min(a[:20,0]),min(a[:20,1])] if len(a)==40 else ['']*10)]
def keys(fn):
 return {(r['name'],r['shape'],int(r['mm']),r['trial']):r['reason'] for r in csv.DictReader(open(root/f'{fn}.csv'))}
A=keys('wrap');B=keys('finalwrap')
bad=[k for k in B if k[0].endswith('20') and A[k]=='drop' and A[(k[0][:-2]+'01',*k[1:])]=='ok']
assert len(bad)==19
def run(fn,ks,params):
 with Pool(22) as p,open(root/f'{fn}.csv','w') as f:
  w=csv.writer(f);w.writerow([*W.header,*'dx dz bend pre thumbPre palmPre firmPre post thumbPost palmPost firmPost minPre minThumb'.split()])
  for r in p.imap(work,[(k,*v) for k in ks for v in params],chunksize=2):
   if fn in ("prebase","pregrid") and r[17:20]==[0,0,0]:assert B[tuple(r[:4])]==r[5]
   w.writerow(r)
if __name__=='__main__':
 run('pregrid',bad,list(itertools.product([0,-8,8],[0,-8,8],[0,.25,.5])))

from morphlab.lencontrol import *
exec(s.replace('sum()<3','sum()<2'),vars(W))
def pinch(arg):
 n,m,k=arg
 # Use the original planning path first, without local repair.
 r=P.run(arg)
 if r[4]=='init':
  r=repair((n,m,k+500));r[2]=k;return [1,*r]
 return [0,*r]
import types
repair=types.FunctionType(P.run.__code__,dict(vars(P)),argdefs=P.run.__defaults__)
src=Path(P.__file__).read_text()
exec(src[src.index('def plan('):src.index('def run(')].replace('.0011 if mode','.0008 if mode'),vars(P))
if __name__=='__main__':
 root=Path('results/length')
 ns=['L'+n+str(i)+str(j) for n in ['H00','S034','S105'] for i in range(3) for j in range(3)]
 with Pool(22) as pool:
  with open(root/'finalside.csv','w') as f:
   w=csv.writer(f);w.writerow('restart name mode trial passed reason peak slip extra valid_ms minN'.split());w.writerows(pool.imap(pinch,[(n,'side',k) for n in ns for k in [*range(12),*range(100,112)]]))
  with open(root/'finalwrap.csv','w') as f:
   w=csv.writer(f);w.writerow(['policy',*W.header]);w.writerows(pool.imap(job,[((n,h,D,k),.003) for n in ns for (h,D),codes in W.bank.items() for k in codes.split()],chunksize=2))

from morphlab import pinch as P,palmneutral as W
from multiprocessing import Pool
import csv,inspect,numpy as np
P.hands=W.hands=[]
exec(inspect.getsource(P.plan).replace('.0011 if mode','bias if mode'),vars(P))
exec(inspect.getsource(P.run).replace('fail=[','global hit;hit=[-1,-1,-1,0];fail=[').replace('if any(c.dist<0 for c in d.contact):return fail','''if any(c.dist<0 for c in d.contact):
  c=min(d.contact,key=lambda c:c.dist);hit=[*sorted(c.geom),-1,-1000*c.dist];return fail''').replace('peak=max','if -1000*c.dist>peak:hit=[*sorted(c.geom),s,-1000*c.dist]\n   peak=max'),vars(P))
exec(inspect.getsource(W.test).replace(' n,h,D,code',' global log;log=[];n,h,D,code').replace('*.35','*reach').replace('  trace.append','  log.append([F[4],F[5],(F[:4]>.01).sum(),up]);trace.append'),vars(W))
def side(arg):
 n,k,val=arg;P.bias=val/1000
 r=P.run((n,'side',k));return [n,k,val,r[4],*P.hit,r[6]]
def wrap(arg):
 n,h,D,k,val=arg;W.reach=val;r=W.test((n,h,D,k));a=np.array(W.log)
 y=[n,h,D,k,val,r[5],r[7]]
 if len(a)==0:return y+['']*11
 def loss(v):
  i=np.flatnonzero(v);return i[0] if len(i) else 501
 return y+list(a[680:700].mean(0))+list(a[700:720].mean(0))+[loss(a[700:,i]<=x) for i,x in enumerate([.01,.05,1])]
if __name__=='__main__':
 ns=['L'+n+i for n in ['H00','S034','S105'] for i in ['01','21','00','20']]
 with Pool(20) as p:
  for f,fn,head,args in [('side',side,'name trial bias reason g1 g2 step depth slip',[(n,k,v) for n in ns for k in [*range(12),*range(100,112)] for v in [1.1,.8,.55]]),('grip',wrap,'name shape mm trial reach reason slip thumb palm digits up thumb20 palm20 digits20 up20 lossT lossP lossD',[(n,h,D,k,v) for n in ns for (h,D),codes in W.bank.items() for k in codes.split() for v in [.35,.20,.50]])]:
   with open('results/length/'+f+'.csv','w') as z:
    w=csv.writer(z);w.writerow(head.split());w.writerows(p.imap(fn,args,chunksize=3))

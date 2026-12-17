from morphlab import p33hand as H,p33evo as E
from morphlab.p33hand import *
import ctypes as C,time
folder=Path('results/p33b')
lib=C.CDLL(str(folder/'rr.so'));branch=lib.run
branch.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_double,C.c_double,C.c_void_p]
def fast(arg):
 t,name,o=arg
 x=H.hand(name);P.xml=lambda t:x
 try:m,d=scene(t,o,'equal')
 finally:P.xml=xml
 ctrl=plan(m,d,t,o);z=B.Measure(m,t,o)
 def observe(m,d,i):
  if i>=400:z(m,d,i)
  else:z.P.append(d.qpos[-7:-4].copy())
 r=B.sim(m,d,t,o,ctrl,observe=observe);passed=0;s=[0]*9;a={}
 if r['valid']:
  # Reuse exact P3.2 end test. Energy and peak depth come from full simulation.
  a=z.end(d,r['depth']);passed=a['passed']
  if passed:
   p=np.asarray(o['pos']);mg=o['mass']*.00981
   for j in range(9):
    clone=copy.copy(d);s[j]=branch(m._address,clone._address,j,mg,o['D'],p.ctypes.data)
 return dict(name=name,t=t,h=o['shape'],i=o['i'],valid=r['valid'],stable=passed,all9=min(s),load=s[2],push=min(s[3:7]),twist=min(s[7:]),total_mJ=r['work_mJ'],slip=r['slip'],depth=r['depth'],palm=a.get('palm'),wrap=a.get('wrap'),dual=a.get('dual'),mask=''.join(map(str,s)))
if __name__=='__main__':
 O=json.load(open(root/'3304.json'));G=list(csv.DictReader(open(root/'HRaw.csv')))
 cases=[]
 for t in '456':
  for win in '10':
   cases.extend([r for r in G if r['t']==t and not r['name'].startswith('base') and r['stable']==win][::3][:24])
 args=[(int(r['t']),r['name'],next(o for o in O if r['h']==o['shape'] and o['i']==int(r['i']))) for r in cases]
 start=time.time()
 with Pool(23) as pool:rows=pool.map(fast,args)
 for a,b in zip(cases,rows):
  for k in ['stable','all9','push','twist','load','valid','slip','total_mJ','depth']:
   if a[k]:assert abs(float(a[k])-b[k])<1e-8,(a,b)
 print('verified',len(rows),time.time()-start)

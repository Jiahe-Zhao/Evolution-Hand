from morphlab.p26dyn import *
def local(arg):
 t,o=arg
 m,d=scene(t,o,'equal')
 return dict(t=t,shape=o['shape'],i=o['i'],j=o['j'],dx=o['dx'],dz=o['dz'],**sim(m,d,t,o,plan(m,d,t,o)))
if __name__=='__main__':
 O=json.load(open(out/'2603.json'));jobs=[]
 for file in ['main200','topo200']:
  for r in csv.DictReader(open(out/(file+'.csv'))):
   if r['res']!='equal' or r['mode']!='B' or r['ok']!='1':continue
   i=int(r['i']);h=r['shape'];base=next(o for o in O if o['shape']==h and o['i']==i)
   for j in range(21):
    o=copy.deepcopy(base);dx,dz=np.random.default_rng([2607,i,shapes.index(h),j]).uniform(-1,1,2) if j else (0,0)
    o.update(dx=dx,dz=dz,j=j);o['pos'][0]+=dx/1000;o['pos'][2]+=dz/1000
    jobs.append((int(r['t']),o))
 with Pool(22) as pool:
  a=pool.map(local,jobs);write('success_repeat',a)
  for t in [4,5,6]:
   b=[r for r in a if r['t']==t];print(t,sum(r['ok'] for r in b if not r['j']),np.array([r['ok'] for r in b if r['j']]).reshape(-1,20).sum(1))

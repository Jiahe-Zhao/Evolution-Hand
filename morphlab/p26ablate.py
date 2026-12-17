from morphlab.p26dyn import *
def one(o):
 m,d=scene(6,o,'equal')
 rows=[]
 for src in [5,6]:
  c=plan(*scene(src,o,'native'),src,o)
  if c is not None:c=tuple(np.r_[q[:25],np.zeros(5)] for q in c)
  rows.append(dict(t=6,shape=o['shape'],i=o['i'],seed=o['seed'],res='equal',mode='park'+str(src),**sim(m,d,6,o,c)))
 return rows
if __name__=='__main__':
 with Pool(8) as pool:
  a=[r for b in pool.map(one,json.load(open(out/'2603.json'))) for r in b]
  write('park',a)
  for s in ['park5','park6']:print(s,Counter(r['reason'] for r in a if r['mode']==s))

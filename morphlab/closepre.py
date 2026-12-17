from morphlab.close25 import *
def inspectrow(arg):
 n,p,diam,k,i=arg;setup(n,p,diam);m,d,gs=D.prep((n,k))
 pitch,roll=[(0,0),(-.005,-.7),(.006,.7),(-.004,.65),(.006,-.7)][i]
 a,e=D.run(m,d,gs,np.array([0,0,roll]),np.array([-.014,-.007,pitch]),340)
 return [*arg,a[-1,39],D.vecs(m,e,[7])[0][-1]*1000]
if __name__=='__main__':
 jobs=[(r['name'],r['policy'],int(r['diam']),int(r['k']),int(r['i'])) for phase in ['new','old'] for r in csv.DictReader(open(out/(phase+'cases.csv'))) if int(r['inside'])]
 with Pool(16) as pool,open(out/'start.csv','w') as f:
  w=csv.writer(f);w.writerow('name policy diam k i middle_N gap_mm'.split());w.writerows(pool.imap(inspectrow,jobs))

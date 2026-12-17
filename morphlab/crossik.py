from morphlab import p2ik as K,refine as R
from multiprocessing import Pool
from pathlib import Path
out=Path('results/cross25');out.mkdir(exist_ok=True)
K.out=R.out=out
names=['LH0020','LS03420','LS10520']
def job(c):
 K.solve(c);R.plan(c)
if __name__=='__main__':
 with Pool(12) as pool:pool.map(job,[(n,i) for n in names for i in range(4)])

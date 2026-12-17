"""Paired inference by stone, retaining the three correlated scale outcomes."""
from bench_mount_size import *
from audit_mount import audit,save
import numpy as np

from scipy.spatial.distance import pdist
def diameter(size,i):
    m,*_=lab.build(f'{size}_m5',i,SEED)
    j=m.geom_dataid[-1]
    a=m.mesh_vertadr[j]
    return pdist(m.mesh_vert[a:a+m.mesh_vertnum[j]]).max()

def verify(n):
    summary=[];cases=[];trials=[];values=[]
    for size in SIZES:
        s,c,t,y=audit(size,ARMS,n,SEED,grid=GRID,reader=read,reference='m5')
        summary.extend(s);cases.extend(c);trials.extend(t)
        values.append(y['m9']-y['m5'])
        for arm in ARMS:
            m,*_=lab.build(f'{size}_{arm}',0,SEED)
            assert m.nexclude==0 and m.opt.disableflags==0 and m.opt.timestep==.001
            for i in range(n):
                r=read(size,arm,i)
                b=read(50,'m5',i)
                assert abs(r['object_mass']-.085)<1e-9 and r['com']==b['com']
                assert r['pos'][:1]+r['pos'][2:]==b['pos'][:1]+b['pos'][2:]
                assert r['radius']==read(size,'m5',i)['radius']
    for i in range(n):
        widths=[diameter(s,i) for s in SIZES]
        np.testing.assert_allclose(np.array(widths)/widths[1],[.8,1,1.2],atol=1e-6)
    return summary,cases,trials,np.array(values)
def main():
    check()
    s,c,t,v=verify(N)
    save('summary.csv',s,OUT);save('cases.csv',c,OUT);save('trials.csv',t,OUT)
    d=np.random.default_rng(8142).integers(0,N,(20000,N))
    effects=[]
    for size,delta in [*zip(SIZES,v),('overall',v.mean(0)),('60_minus_40',v[2]-v[0])]:
        for j,metric in enumerate(['strict','first','first9']):
            x=delta[:,j]
            lo,hi=np.percentile(x[d].mean(1)*100,[2.5,97.5])
            effects.append(dict(size=size,metric=metric,pp=x.mean()*100,low=lo,high=hi,
                gained=sum(x>0) if size in SIZES else '',lost=sum(x<0) if size in SIZES else ''))
    save('effects.csv',effects,OUT)
    print(len(t),sum(r['blocked'] for r in c))
    for r in s:print(r)
if __name__=='__main__':main()

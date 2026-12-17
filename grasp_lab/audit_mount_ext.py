"""Paired validation of the H54 extended search, including calibration failures."""
from bench_mount_ext import *
from audit_mount import check_split,stones,save,audit
import numpy as np
import csv

def check_ids():
    ids=set(check_split(TEST))
    assert ids.isdisjoint(stones(728491,64)+stones(817206,64))

def compare(y,arms):
    draws=np.random.default_rng(4971).integers(0,64,(20000,64))
    effects=[]
    pairs=[(k,REF) for k in arms[1:]]+[(arms[1],k) for k in arms[2:]]
    for k,h in pairs:
        for j,metric in enumerate(['strict','first','first9']):
            delta=y[k][:,j]-y[h][:,j]
            lo,hi=np.percentile(100*delta[draws].mean(axis=1),[2.5,97.5])
            effects.append(dict(key=k,vs=h,metric=metric,pp=100*delta.mean(),
                                low=lo,high=hi,gained=sum(delta>0),lost=sum(delta<0)))
    return effects

def main():
    check_ids()
    lock=json.loads((OUT/'selection.json').read_text())
    assert lock==select()
    for k in GRID:
        m,*_=lab.build(k,0)
        assert m.nexclude==0 and m.opt.disableflags==0 and m.opt.timestep==.001
        assert m.geom('palm_plate').id==0 and m.geom('link_1_0').id==17
    opts=dict(grid=GRID,reader=read,reference=REF)
    s,c,t,y=audit('search',GRID,32,lab.SEED,**opts)
    old={int(r['case']):r for r in csv.DictReader(open('mount_scan/cases.csv'))
         if r['split']=='search' and r['key']=='p3a6'}
    for r in c:
        if r['key']==REF:
            assert all(int(old[r['case']][f])==r[f] for f in ('stone','first','first9','strict','tries','over','blocked'))
    arms=lock['arms']
    a,b,d,u=audit('test',arms,64,TEST,**opts)
    save('summary.csv',s+a,OUT)
    save('cases.csv',c+b,OUT)
    save('trials.csv',t+d,OUT)
    save('effects.csv',compare(u,arms),OUT)
    blocked=[dict(split=r['split'],key=r['key'],case=r['case'],
                  remaining=read(r['split'],r['key'],r['case']-1)['remaining']) for r in c+b if r['blocked']]
    (OUT/'blocked.json').write_text(json.dumps(blocked,indent=2)+'\n')
    print(len(t),len(d),len(blocked),lock)
    for r in a:print(r)
if __name__=='__main__':main()

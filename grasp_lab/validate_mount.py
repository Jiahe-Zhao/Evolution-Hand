"""Independent paired check of the selected mount, with no search on these objects."""
import bench_structure as lab
from audit_structure import verify_attempt,write
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import json
STONE_SEED=94278
DEST=lab.Path('runs/mount_validation')
def run():
    lab.Path('structure').mkdir(exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    stones={lab.sample('rock',42000+STONE_SEED,i)['stone'] for i in range(32)}
    assert len(stones)==32
    for f in ['critic-v3-report.json','critic-v2-report.json','critic-report.json']:
        s=json.load(open(f))
        for k in ('train','val','test'):assert not stones.intersection(s[k]['stones'])
    assert not stones.intersection(x['stone'] for x in json.load(open('topology/summary.json'))['objects'].values())
    with ProcessPoolExecutor(max_workers=6) as pool:
        fs=[pool.submit(lab.job,k,i,STONE_SEED,DEST) for i in range(32) for k in ['H54','rz+']]
        for f in fs:print(f.result(),flush=True)
    rows=[]
    for i in range(32):
        pair=[json.load(open(DEST/f'{k}_{i}.json')) for k in ['H54','rz+']]
        assert all(pair[0][k]==pair[1][k] for k in ('pos','com','stone','torque','mass','arc','base'))
        for r in pair:
            a=r['attempts']
            for t in a:verify_attempt(t)
            rows.append(dict(key=r['key'],case=i+1,stone=r['stone'],seed=STONE_SEED,valid=int(bool(a)),
                first=int(bool(a) and a[0]['stable']),strict=int(bool(a) and a[-1]['all9']),
                tries=len(a),over08=sum(t['depth']>.8 for t in a)))
    write('independent.csv',rows)
    for m in ['first','strict']:
        y=np.array([r[m] for r in rows]).reshape(32,2)
        d=y[:,1]-y[:,0]
        print(m,y.sum(0),sum(d>0),sum(d<0),100*np.quantile(np.random.default_rng(419).choice(d,(20000,32)).mean(1),[.025,.975]))
if __name__=='__main__':run()

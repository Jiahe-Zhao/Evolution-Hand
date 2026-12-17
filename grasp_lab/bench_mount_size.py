"""Paired object scale comparison with frozen H54 mounts."""
from bench_mount import lab,score,Path,json,os,time,ProcessPoolExecutor,as_completed
from audit_mount import stones
import csv
ROOT=Path('runs/mount_size')
OUT=Path('mount_size')
N=200
SEED=385220
SIZES=(40,50,60)
ARMS=('m5','m9')
GRID={k:(int(k[1]),15) for k in ARMS}
for size in SIZES:
    for k in ARMS:
        lab.V[f'{size}_{k}']=lab.Variant(check_mount=True,dx=-GRID[k][0],rz=15,size_mm=size)
def check():
    prior=set(json.load(open('reference/stones.json')))
    for f in ['structure/independent.csv','mount_scan/cases.csv','mount_scan/confirm_cases.csv','mount_ext/cases.csv']:
        prior.update(int(r['stone']) for r in csv.DictReader(open(f)))
    for path in Path('.').glob('critic*report.json'):
        d=json.load(open(path))
        for k in ('train','test','val'):prior.update(map(int,d[k]['stones']))
    ids=set(stones(SEED,N))
    assert len(ids)==N and not ids.intersection(prior)
def read(split,k,i):
    row=json.loads((ROOT/f'{split}_{k}_{i}.json').read_bytes())
    assert row['key']==f'{split}_{k}' and row['size_mm']==int(split)
    row['key']=k
    return row
if __name__=='__main__':
    check()
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True)
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','7'))) as pool:
        jobs=[pool.submit(lab.job,k,i,SEED,ROOT) for i in range(N) for size in SIZES
              for arm in ARMS for k in [f'{size}_{arm}'] if not (ROOT/f'{k}_{i}.json').exists()]
        for n,f in enumerate(as_completed(jobs)): print(n+1,len(jobs),round(time.monotonic()-t,1),*f.result(),flush=True)

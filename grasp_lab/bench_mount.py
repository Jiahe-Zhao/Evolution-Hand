"""H54 paired mount sweep. Freeze the selection before evaluating unseen stones."""
import bench_structure as lab
from bench_structure import Path,json,os,time,ProcessPoolExecutor,as_completed
ROOT=Path('runs/mount_full')
OUT=Path('mount_scan')
GRID={f'p{x}a{y}':(5*x/3,2.5*y) for x in range(7) for y in range(7)}
for key,(mm,deg) in GRID.items():
    lab.V[key]=lab.Variant(check_mount=True,dx=-mm,rz=deg)
CONTROL=['p0a0','p0a3','p3a0','p3a3']
TEST=728491
def read(split,k,i):
    return json.loads((ROOT/split/f'{k}_{i}.json').read_bytes())
def score(rows):
    a=[r['attempts'] for r in rows]
    return dict(n=len(a),strict=sum(any(t['all9'] for t in b) for b in a),
        first=sum(bool(b) and b[0]['stable'] for b in a),
        first9=sum(bool(b) and b[0]['all9'] for b in a),
        over=sum(t['depth']>.8 for b in a for t in b),tries=sum(map(len,a)),
        blocked=sum(not b for b in a))
def select():
    def rank(k):
        s=score([read('search',k,i) for i in range(32)])
        return (-s['strict'],-s['first'],s['blocked'],s['over'],s['tries'],int(k[1])**2+int(k[3])**2,k)
    best=min(GRID,key=rank)
    joint=min((k for k in GRID if min(GRID[k])>0),key=rank)
    arms=list(dict.fromkeys(CONTROL+[best,joint,joint[:2]+'a0','p0'+joint[2:]]))
    return dict(best=best,joint=joint,arms=arms)
def run(pool,split,keys,n,seed):
    dest=ROOT/split
    dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    fs=[pool.submit(lab.job,k,i,seed,dest) for i in range(n) for k in keys if not (dest/f'{k}_{i}.json').exists()]
    for j,f in enumerate(as_completed(fs)):
        print(split,j+1,len(fs),round(time.monotonic()-start,1),*f.result(),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','7'))) as pool:
        run(pool,'search',GRID,32,lab.SEED)
        lock=select()
        print(lock,flush=True)
        (OUT/'selection.json').write_text(json.dumps(lock,indent=2)+'\n')
        run(pool,'test',lock['arms'],64,TEST)

"""H54 extension with an unchanged controller and a locked, paired confirmation."""
from bench_mount import lab,score,Path,json,os,time,ProcessPoolExecutor,as_completed
ROOT=Path('runs/mount_ext')
OUT=Path('mount_ext')
GRID={f'e{x}a{y}':(3+x,15+2.5*y) for x in range(8) for y in range(7)}
for key,(mm,deg) in GRID.items():
    lab.V[key]=lab.Variant(check_mount=True,dx=-mm,rz=deg)
REF='e2a0'
TEST=934721
def read(split,k,i):
    return json.loads((ROOT/split/f'{k}_{i}.json').read_bytes())
def select():
    def rank(k):
        s=score([read('search',k,i) for i in range(32)])
        return (-s['strict'],-s['first'],s['blocked'],s['over'],s['tries'],(int(k[1])-2)**2+int(k[3])**2,k)
    best=min(GRID,key=rank)
    challenger=min((k for k in GRID if k!=REF),key=rank)
    arms=list(dict.fromkeys([REF,challenger,'e2'+challenger[2:],challenger[:2]+'a0']))
    return dict(best=best,challenger=challenger,arms=arms)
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

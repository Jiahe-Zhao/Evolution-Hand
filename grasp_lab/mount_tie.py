"""Supplementary check of the other joint leader. Never revise selection.json."""
from bench_mount import *
if __name__=='__main__':
    lock=json.loads((OUT/'selection.json').read_text())
    totals={k:score([read('search',k,i) for i in range(32)])['strict'] for k in GRID}
    tied=[k for k in GRID if totals[k]==totals[lock['best']] and k not in lock['arms']]
    (OUT/'supplement.json').write_text(json.dumps(tied)+'\n')
    with ProcessPoolExecutor(max_workers=3) as pool:
        run(pool,'test',tied,64,TEST)

"""Unseen confirmation after identifying the excluded pair on the first test set."""
from audit_mount import *
FRESH=817206
def confirm():
    lock=json.loads((OUT/'selection.json').read_text())
    assert lock==select()
    keys=lock['arms']+json.loads((OUT/'supplement.json').read_text())
    ids=stones(FRESH,64)
    assert check_split(FRESH)==ids and not set(ids).intersection(stones(TEST,64))
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','7'))) as pool:
        run(pool,'confirm',keys,64,FRESH)
    s,c,t,y=audit('confirm',keys,64,FRESH)
    save('confirm_summary.csv',s)
    save('confirm_cases.csv',c)
    save('confirm_trials.csv',t)
    save('confirm_effects.csv',compare('confirm',y,lock))
    import plot_mount
    grid=[r for r in csv.DictReader(open(OUT/'summary.csv')) if r['split']=='search']
    plot_mount.plot(grid+s,lock)
    import movie_mount
    movie_mount.run('confirm',FRESH)
if __name__=='__main__':confirm()

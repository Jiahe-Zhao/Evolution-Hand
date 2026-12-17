"""Check all arms and report paired effects in percentage points."""
from bench_mount import *
from audit_topology import verify_attempt
import numpy as np
import csv
def stones(seed,n):
    return [lab.sample('rock',42000+seed,i)['stone'] for i in range(n)]
def check_split(seed=TEST):
    ids=stones(seed,64)
    prior=set(stones(lab.SEED,32)+json.load(open('reference/stones.json')))
    prior.update(int(r['stone']) for r in csv.DictReader(open('structure/independent.csv')))
    for file in ['critic-report.json','critic-v2-report.json','critic-v3-report.json']:
        data=json.load(open(file))
        for k in ('train','val','test'):
            prior.update(map(int,data[k]['stones']))
    assert len(set(ids))==64 and not prior.intersection(ids)
    return ids
def save(name,rows,folder=OUT):
    with (folder/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def audit(split,keys,n,seed,*,grid=GRID,reader=read,reference=CONTROL[0]):
    ids=stones(seed,n)
    summary=[];cases=[];trials=[];outcomes={}
    base=[reader(split,reference,i) for i in range(n)]
    for k in keys:
        mm,deg=grid[k]
        rows=[reader(split,k,i) for i in range(n)]
        for i,(r,ref) in enumerate(zip(rows,base)):
            assert r['key']==k and r['stone']==ids[i] and r['case']==i+1
            assert all(r[f]==ref[f] for f in ('stone','pos','com','mass','bend','thumb','arc','spread','torque'))
            assert r['hand']=='H54' and r['dof']==25 and r['neq']==0
            np.testing.assert_allclose(np.subtract(r['base'],ref['base'])*1000,[grid[reference][0]-mm,0,0],atol=1e-7)
            a=np.radians(deg/2)
            np.testing.assert_allclose(r['quat'],[np.cos(a),0,0,np.sin(a)],atol=1e-8)
            ts=r['attempts']
            assert (not ts)==bool(r['remaining'])
            assert len(ts)<=5 and not any(t['all9'] for t in ts[:-1])
            assert not ts or len(ts)==5 or ts[-1]['all9']
            for j,t in enumerate(ts):
                verify_attempt(t)
                trials.append(dict(split=split,key=k,case=i+1,trial=j+1,stone=ids[i],
                    **{f:t[f] for f in ['gain','mask','stable','all9','slip','depth','drift','contact','stop','reason','chosen']}))
            cases.append(dict(split=split,key=k,case=i+1,stone=ids[i],**score([r])))
        summary.append(dict(split=split,key=k,root_mm=mm,z_deg=deg,**score(rows)))
        outcomes[k]=np.array([[c[m] for m in ('strict','first','first9')] for c in cases[-n:]])
    return summary,cases,trials,outcomes

def compare(split,y,lock):
    a,b,c,d=CONTROL
    n=len(y[a])
    draws=np.random.default_rng(7391).integers(0,n,(20000,n))
    pairs=[(b,a),(c,a),(d,a),(d,b),(d,c)]
    interactions=[(a,b,c,d)]
    for k in dict.fromkeys([lock['best'],lock['joint']]):
        u,v='p0'+k[2:],k[:2]+'a0'
        pairs.extend((k,h) for h in (a,b,c,d,u,v) if h!=k)
        if k not in (a,u,v):interactions.append((a,u,v,k))
    if split!='search':
        pairs.extend((lock['best'],k) for k in y if k not in lock['arms'])
    out=[]
    def effect(label,delta,paired):
        for j,m in enumerate(('strict','first','first9')):
            diff=delta[:,j]
            lo,hi=np.percentile(diff[draws].mean(axis=1)*100,[2.5,97.5])
            out.append(dict(split=split,metric=m,effect=label,pp=diff.mean()*100,low=lo,high=hi,
                gained=sum(diff>0) if paired else '',lost=sum(diff<0) if paired else ''))
    for k,h in dict.fromkeys(pairs):
        effect(f'{k}-{h}',y[k]-y[h],True)
    for a,b,c,d in dict.fromkeys(interactions):
        effect(f'{d}-{b}-{c}+{a}',y[d]-y[b]-y[c]+y[a],False)
    return out

def main():
    check_split()
    lock=json.loads((OUT/'selection.json').read_text())
    assert lock==select()
    s,c,t,y=audit('search',GRID,32,lab.SEED)
    for k in GRID:
        m,*_=lab.build(k,0)
        assert m.nexclude==0 and m.opt.disableflags==0 and m.opt.timestep==.001
        assert m.geom('palm_plate').id==0 and m.geom('link_1_0').id==17
    old={(r['key'],int(r['case'])):r for r in csv.DictReader(open(OUT/'legacy/cases.csv')) if r['split']=='search'}
    assert all(int(old[r['key'],r['case']]['stone'])==r['stone'] for r in c)
    extras=json.loads((OUT/'supplement.json').read_text())
    v,w,z,u=audit('test',lock['arms']+extras,64,TEST)
    save('summary.csv',s+v)
    save('cases.csv',c+w)
    save('trials.csv',t+z)
    save('effects.csv',compare('search',y,lock)+compare('test',u,lock))
    print(len(t),len(z),lock)
    for r in v:print(r)
if __name__=='__main__':main()

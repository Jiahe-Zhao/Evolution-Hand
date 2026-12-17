"""Recompute outcomes, audit every paired attempt, and bootstrap whole stones."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
from bench_topology import HANDS,N,OUT,SEED,config,sample
DEST=Path('topology')

def write_csv(name,rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def verify_attempt(t):
    assert (t['generated'],t['criticCount'],t['previews'])==(12,12,2)
    assert sum(r['count'] for r in t['cemRounds'])==12
    assert t['criticVersion']=='v3' and t['experienceId'] is None
    assert np.isfinite([t['gain'],t['slip'],t['depth'],t['drift']]).all()
    assert len(t['mask'])==9 and set(t['mask'])<=set('01')
    assert bool(t['stable'])==(t['stop']==1199 and t['depth']<=.8 and t['slip']<=10 and t['drift']<=1 and t['contact']>=90)
    assert bool(t['all9'])==(t['stable'] and t['mask']=='111111111')
    assert t['stable'] or t['mask']=='000000000'

def summarize(rows):
    n=len(rows)
    v=sum(r['valid'] for r in rows)
    first=sum(r['hold1'] for r in rows)
    strict=sum(r['all9_1'] for r in rows)
    d=v-strict
    e,f=[sum(r[a] for r in rows) for a in 'EF']
    gain=sum(r['F']>r['E'] for r in rows)
    loss=sum(r['F']<r['E'] for r in rows)
    return dict(n=n,valid=v,first_hold=first,first_all9=strict,failed=d,
                E_recovered=e-strict,F_recovered=f-strict,E=e,F=f,
                added=gain,lost=loss,net=f-e,first_pct=100*first/n,
                E_recovery_pct=100*(e-strict)/d if d else None,F_recovery_pct=100*(f-strict)/d if d else None,
                E_pct=100*e/n,F_pct=100*f/n,delta_pp=100*(f-e)/n,
                **{a+'_mean':sum(r[a+'_tries'] for r in rows)/v for a in 'EF'})

def audit():
    DEST.mkdir(exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha('critic-v3.npz')==json.load(open('critic-v3-report.json'))['sha256']
    assets={h:sha('results/p41/'+h+'.xml') for h in HANDS}
    assert len(set(assets.values()))==20
    stones={};pairs=[];attempts=[];models=[]
    for h in HANDS:
        hand=[]
        for i in range(N):
            ef=json.loads((OUT/f'{h}_{i:02}.json').read_text())
            assert ef[0]['attempts'][:1]==ef[1]['attempts'][:1]
            assert ef[0]['remaining']==ef[1]['remaining']
            assert ef[0]['obj']['pregrasp']==ef[1]['obj']['pregrasp']
            first=ef[0]['attempts'][:1]
            r=dict(hand=h,case=i+1,stone=ef[0]['obj']['stone'],valid=int(bool(first)),
                   hold1=int(bool(first) and first[0]['stable']),all9_1=int(bool(first) and first[0]['all9']))
            for arm,s in zip('EF',ef):
                o=s['obj'];a=s['attempts']
                assert (s['arm'],s['hand'],s['i'])==(arm,h,i)
                assert s['nu']==5+(int(h[1])-1)*(int(h[2])+1)
                assert abs(s['torque']-17.2)<1e-5 and o['digits']=={}
                obj={k:o[k] for k in ('stone','pos','com','mass','mu','D','shape')}
                assert stones.setdefault(i,obj)==obj
                assert obj['stone']==sample('rock',42000+SEED,i)['stone']
                assert bool(s['remaining'])== (not a)
                assert len(a)<=5 and not any(t['all9'] for t in a[:-1])
                if a:assert len(a)==5 or a[-1]['all9']
                r[arm]=int(bool(a) and a[-1]['all9']);r[arm+'_tries']=len(a)
                for j,t in enumerate(a):
                    verify_attempt(t)
                    assert t['attempt']==j+1 and len(t['target'])==s['nu']
                    if arm=='F' and j:
                        p=a[j-1];kind=t['recovery']
                        assert t['failedBranches']==([k for k,x in enumerate(p['mask']) if x=='0'] if p['stable'] else [])
                        assert (p['target']==t['target'])==(kind!='repose')
                        if kind=='ease':assert t['gain']<p['gain']
                        if kind=='tighten':assert t['gain']>p['gain']
                    attempts.append(dict(hand=h,case=i+1,arm=arm,step=j+1,action=t['action'],route=t.get('recovery',''),
                       mode=t['mode'],gain=t['gain'],hold=t['stable'],mask=t['mask'],all9=t['all9'],depth_mm=t['depth'],
                       slip_mm=t['slip'],drift_mm=t['drift'],contact_steps=t['contact'],stop=t['stop'],reason=t['reason'],
                       candidates=t['generated'],previews=t['previews']))
            pairs.append(r);hand.append(r)
        models.append(dict(hand=h,dof=s['nu'],**summarize(hand)))
    assert len({o['stone'] for o in stones.values()})==N
    write_csv('paired.csv',pairs);write_csv('hands.csv',models);write_csv('attempts.csv',attempts)
    groups=[]
    for axis,values in [(1,'23456'),(2,'1234')]:
        for val in values:
            groups.append(dict(group=('fingers' if axis==1 else 'segments'),value=val,**summarize([r for r in pairs if r['hand'][axis]==val])))
    write_csv('groups.csv',groups)
    # Keep all 20 topologies paired within each bootstrap draw.
    idx=np.random.default_rng(115).integers(N,size=(20000,N))
    def arr(k):return np.array([r[k] for r in pairs]).reshape(len(HANDS),N)
    delta=arr('F')-arr('E');failed=arr('valid')-arr('all9_1')
    def ci(a,n):
        return np.quantile(100*a.sum(0)[idx].sum(1)/n.sum(0)[idx].sum(1),[.025,.975]).tolist()
    common=arr('valid').all(0)
    intervals=dict(final_delta_pp=ci(delta,np.ones_like(delta)),recovery_delta_pp=ci(delta,failed))
    # Compare two levels of one factor on each stone, averaging over the other.
    contrasts=[]
    for axis,levels in [(1,'23456'),(2,'1234')]:
        for lo,hi in list(zip(levels,levels[1:]))+[(levels[0],levels[-1])]:
            rows0=[j for j,h in enumerate(HANDS) if h[axis]==lo]
            rows1=[j for j,h in enumerate(HANDS) if h[axis]==hi]
            for key in ('hold1','E','F','F-E'):
                y=delta if key=='F-E' else arr(key)
                diff=(y[rows1]-y[rows0]).mean(0)*100
                low,high=np.quantile(diff[idx].mean(1),[.025,.975])
                contrasts.append(dict(factor='fingers' if axis==1 else 'segments',low=lo,high=hi,
                    measure=key,delta_pp=diff.mean(),lower95=low,upper95=high))
    write_csv('contrasts.csv',contrasts)
    overall=summarize(pairs)
    report=dict(seed=SEED,overall=overall,intervals=intervals,common_valid_stones=int(common.sum()),
                peak_violations={a:sum(t['depth_mm']>.8 and t['arm']==a for t in attempts) for a in 'EF'},
                models=assets,objects=stones,config={a:config('H54',a) for a in 'EF'})
    report['first_outcomes']=dict(Counter(t['reason'] for t in attempts if t['arm']=='E' and t['step']==1))
    report['retry_routes']={route:dict(count=len(rows),passed=sum(t['all9'] for t in rows))
        for route in ('tighten','ease','repose') for rows in [[t for t in attempts if t['route']==route]]}
    report['attempt_count']={a:sum(t['arm']==a for t in attempts) for a in 'EF'}
    report['model_mass_g']=[min(json.loads((OUT/f'{h}_00.json').read_text())[0]['massG'] for h in HANDS),
                            max(json.loads((OUT/f'{h}_00.json').read_text())[0]['massG'] for h in HANDS)]
    report['artifacts']={f:sha(f) for f in ('physics.py','recovery.py','retry.py','cem.py','critic-v3.npz','../morphlab/p33rr.c')}
    (DEST/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(overall,intervals,report['peak_violations'],common.sum())
    for r in models:print(*(r[k] for k in ['hand','valid','first_hold','first_all9','E','F','added','lost']))
if __name__=='__main__':audit()

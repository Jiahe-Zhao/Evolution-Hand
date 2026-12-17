"""Paired structural contrasts. Success includes all nine physical branches."""
from bench_structure import *
from audit_topology import verify_attempt
import csv
from dataclasses import asdict
DEST=Path('structure')
def write(name,rows):
    with open(DEST/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def load(k,i):return json.loads((WORK/f'{k}_{i}.json').read_text())
def audit():
    DEST.mkdir(exist_ok=True)
    base=json.load(open('topology/summary.json'))
    old={(x['hand'],int(x['case'])):x for x in csv.DictReader(open('topology/paired.csv'))}
    for h,digest in base['models'].items():
        assert hashlib.sha256(Path(f'results/p41/{h}.xml').read_bytes()).hexdigest()==digest
    scores={};totals=[];pairs=[];logs=[]
    for k,v in V.items():
        s=[load(k,i) for i in range(N)]
        metrics=[]
        for i,r in enumerate(s):
            a=r['attempts'];o=base['objects'][str(i)]
            assert all(r[z]==o[z] for z in ('stone','pos','com'))
            assert (r['key'],r['hand'],r['case'])==(k,v.hand,i+1)
            assert abs(r['mass']-base['model_mass_g'][0]/1000)<1e-9
            assert r['neq']==4*v.couple and r['dof']==5+(int(v.hand[1])-1)*(1+int(v.hand[2]))
            assert abs(r['arc']-(v.arc or min(4.5,int(v.hand[2])*1.5)))<1e-7
            if v.torque not in ('match','low'):assert abs(r['torque']-17.2)<1e-6
            if v.torque in ('shift','match'):assert abs(r['bend']-refcap('H54'))<1e-7
            if v.torque=='low':assert abs(r['bend']-refcap('H64'))<1e-7
            h0=load(v.hand,i)
            assert np.allclose(np.subtract(r['base'],h0['base'])*1000,[v.dx,0,v.dz])
            assert np.allclose(r['quat'],np.roll(Rotation.from_euler('yz',[v.ry,v.rz],degrees=True).as_quat(),1))
            assert bool(a)==(not r['remaining']) and len(r['motion'])==len(a)
            assert not any(t['all9'] for t in a[:-1]) and (not a or len(a)==5 or a[-1]['all9'])
            for j,(t,m) in enumerate(zip(a,r['motion'])):
                verify_attempt(t)
                assert t['attempt']==j+1 and m['steps']==t['stop']+1
                logs.append(dict(key=k,case=i+1,trial=j+1,gain=t['gain'],mask=t['mask'],hold=t['stable'],strict=t['all9'],
                   reason=t['reason'],slip_mm=t['slip'],depth_mm=t['depth'],**m))
            first=int(bool(a) and a[0]['stable'])
            strict=int(bool(a) and a[-1]['all9'])
            if k==v.hand:
                ref=old[k,i+1]
                assert [first,strict,len(a)]==[int(ref[n]) for n in ('hold1','E','E_tries')]
                orig=OUT/f'{k}_{i:02}.json'
                if orig.exists():assert json.load(open(orig))[0]['attempts']==a
            equal=a==h0['attempts']
            metrics.append([first,strict])
            pairs.append(dict(key=k,case=i+1,stone=r['stone'],valid=int(bool(a)),tries=len(a),first=first,
                strict=strict,original=int(old[v.hand,i+1]['E']),same_trace=int(equal)))
        scores[k]=np.array(metrics)
        mts=[m for r in s for m in r['motion']]
        x=s[0]
        totals.append(dict(key=k,hand=v.hand,valid=sum(bool(r['attempts']) for r in s),
            first=int(scores[k][:,0].sum()),strict=int(scores[k][:,1].sum()),tries=len(mts),
            torque=x['torque'],flex_cap=x['bend'],spread_cap=x['spread'],thumb_cap=x['thumb'],arc=x['arc'],
            max_actual_arc=max(m['arc_max'] for m in mts),max_link_error=max(m['link_error'] for m in mts),
            peak_util=max(m['peak_load'] for m in mts),bend_util=max(m['bend_load'] for m in mts),
            sat_trials=sum(m['any_sat']>0 for m in mts),sat_steps=sum(m['any_sat'] for m in mts),
            over08=sum(r['depth_mm']>.8 for r in logs if r['key']==k),
            same_cases=sum(r['same_trace'] for r in pairs if r['key']==k)))
    ix=np.random.default_rng(419).integers(N,size=(20000,N))
    contrasts=[]
    for k,h in [(k,v.hand) for k,v in V.items() if k!=v.hand]+[('link_sync','four_link'),('link_sync','free_sync'),('H64','H54'),('H54','H53'),('four_short','three_short'),('four_short','H52'),('four_link','four_short_link'),('four_short','four_short_link')]:
        for j,metric in enumerate(['first','strict']):
            d=scores[k][:,j]-scores[h][:,j]
            lo,hi=np.quantile(d[ix].mean(1)*100,[.025,.975])
            contrasts.append(dict(variant=k,reference=h,metric=metric,added=int(sum(d>0)),lost=int(sum(d<0)),delta_pp=d.mean()*100,lo=lo,hi=hi))
    write('summary.csv',totals);write('contrasts.csv',contrasts);write('cases.csv',pairs);write('trials.csv',logs)
    (DEST/'variants.json').write_text(json.dumps({k:asdict(v) for k,v in V.items()},indent=2))
    for r in totals:print(r['key'],r['valid'],r['first'],r['strict'],r['sat_trials'],round(r['peak_util'],3),r['over08'],r['same_cases'])
if __name__=='__main__':audit()

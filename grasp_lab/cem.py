"""Bounded diagonal cross-entropy search over joint closure targets."""
import numpy as np
from itertools import islice
from physics import paths
import critic,failure

def generate(c,m,o,rng,refs,mode,gain,known,history,used):
    budget=c['paths']
    version=c.get('criticVersion','v1')
    neural=c.get('useCritic') and o['shape']=='rock'
    enabled=c.get('useCEM') and neural and version in ('v2','v3') and budget>=6
    joint=enabled and c.get('optimizeGrip',version=='v3')
    staged=joint and version=='v3' and c.get('stageGrip',False)
    if staged:
        joint=False
    # Paired experiments must not consume posture draws when sampling grip.
    force_rng=np.random.Generator(rng.bit_generator.jumped()) if joint and c.get('independentGripRng') else rng
    gains=np.full(budget,float(gain))
    gmean,gstd=gain,.36
    mixed=refs and c.get('guardExperience',True) and c['short']>=2 and budget>=2
    split=budget-len(refs) if mixed else 0
    sizes=[budget]
    if enabled:
        free=budget-len(refs)
        split=max(1,free//3) if refs else 0
        n=len(refs)+split if refs else (budget+1)//2
        if budget-n<2:
            split=budget-2-len(refs)
            n=budget-2
        sizes=[n,(budget-n)//2,budget-n-(budget-n)//2]
        o['_ends']=[None]*budget
        o['_cemEnds']=[]
        for k,ref in enumerate(refs):o['_ends'][split+k]=ref[0]
    mapped={split+i:r for i,r in enumerate(refs)}
    plans=[];predictions={};bonus={};penalties={};log=[]
    stream=paths(m,o,rng)
    lo,hi=m.jnt_range[:m.nu].T
    sigma=(hi-lo)*.125
    mean=None
    def value(item):
        score,plan=item
        idx=plan[3][2]
        return score+bonus.get(idx,0)-penalties.get(idx,(0,None))[0]
    for gen,count in enumerate(sizes):
        fixed=staged and gen==2
        if fixed:
            # Reuse the winner's exact contact plan. Only change pressure.
            fresh=[a for a in plans if a[1][3][0].round(5).tobytes() not in used]
            score,anchor=max(fresh or plans,key=value)
            q,dirs,source,touches,ok=anchor[3]
            ref=mapped.get(source)
            base_gain=float(ref[2]['gain']) if ref else float(gains[source])
            gains[source]=base_gain
            grid=[1.35,1.8,.85,1.1,1.55,1.9] + np.linspace(.85,1.9,count+4).tolist()
            variants=[]
            for g in grid:
                if abs(g-base_gain)>.025 and g not in variants:variants.append(g)
                if len(variants)==count:break
            batch=[]
            for idx,g in enumerate(variants,len(plans)):
                gains[idx]=g
                batch.append((score,(*anchor[:3],(q,dirs,idx,touches,ok),anchor[4])))
                if ref:mapped[idx]=(*ref[:2],dict(ref[2],gain=g))
        elif gen:
            eligible=[item for item in plans if item[1][3][0].round(5).tobytes() not in used] or plans
            elite=sorted(eligible,key=value,reverse=True)[:max(2,int(np.ceil(.25*len(eligible))))]
            ends=np.array([o['_cemEnds'][p[3][2]] for _,p in elite])
            mean=ends.mean(0) if mean is None else .75*ends.mean(0)+.25*mean
            sigma=np.maximum(.025*(hi-lo),.65*ends.std(0)+.35*sigma)
            o['_ends'][len(plans):len(plans)+count]=list(np.clip(rng.normal(mean,sigma,(count,m.nu)),lo,hi))
        if joint:
            start=len(plans)
            if gen:
                eg=gains[[p[3][2] for _,p in elite]]
                gmean=.8*eg.mean()+.2*gmean
                gstd=max(.09,.65*eg.std()+.35*gstd)
            gains[start:start+count]=np.clip(force_rng.normal(gmean,gstd,count),.85,1.90)
            if not gen:
                gains[0]=np.clip(gain,.85,1.90)
                if split>=2:gains[1]=1.65
                for k,ref in mapped.items():gains[k]=ref[2]['gain']
        if not fixed:batch=list(islice(stream,count))
        samples=[];indices=[]
        for _,plan in batch:
            q,_,idx,_,_=plan[3]
            ref=mapped.get(idx)
            control,force=(ref[2]['mode'],ref[2]['gain']) if ref else (mode,float(gains[idx]))
            if c.get('avoidFailures'):
                penalties[idx]=failure.penalty(q,control,force,known,history)
            if neural:
                samples.append(critic.features(m,c['_hand'],o,q,control,force));indices.append(idx)
        if neural:
            for idx,pred in zip(indices,critic.details(samples,version)):
                predictions[idx]=pred
                stable,strict=pred['hold'],pred['strict']
                holdonly=c['task']=='撤托持握'
                bonus[idx]=10*stable if holdonly else 5*stable+12*strict
                if version=='v3':
                    bonus[idx]-=6*pred['penetration']+.22*pred['slipMM']
                    if not holdonly:
                        b=pred['branches']
                        bonus[idx]+=stable*(3*min(b)+2*sum(b)/9)
                        if c.get('focusFailures'):
                            bonus[idx]+=4*stable*float(np.mean([b[j] for j in c['focusFailures']]))
        plans.extend(batch)
        if enabled:
            if fixed:
                plans=[(score,anchor)]+batch
                assert all(p[3][0] is q and p[3][1] is dirs for _,p in plans)
            best=max(plans,key=value)
            log.append(dict(gains=gains[len(plans)-count:len(plans)].tolist() if joint else [],count=count,best=float(value(best)),bestId=best[1][3][2],
                            elite=[p[3][2] for _,p in elite] if gen else [],sigma=float(np.mean(sigma/(hi-lo)))))
            if fixed:
                log[-1].update(stage='grip',source=source,pose=q.tolist(),rates={str(p[3][2]):float(gains[p[3][2]]) for _,p in plans},elite=[source])
    o.pop('_ends',None);o.pop('_cemEnds',None)
    assert (len(predictions) if staged else len(plans))==budget
    fresh=[item for item in plans if item[1][3][0].round(5).tobytes() not in used]
    plans=fresh or plans
    changed=max(plans,key=lambda p:p[0])[1][3][2]!=max(plans,key=value)[1][3][2]
    return [(value(item),item[1]) for item in plans],mapped,penalties,predictions,bonus,log,changed,gains

"""Choose a retry from measured failures. Branch indices match p33rr.c."""
import numpy as np
import critic,failure

def decide(history):
    x=history[-1]
    failed=[j for j,v in enumerate(x['mask']) if v=='0'] if x['stable'] else []
    g=x['gain']
    # Never spend two consecutive retries searching the same pose.
    if x.get('recovery') in ('tighten','ease'):
        return 'repose',failed
    if x['depth']>.8:
        return ('ease' if g>.95 else 'repose'),failed
    if not x['stable']:
        # Near the end of the hold: slip may be recoverable without moving.
        late=x['stop']>=990 and x['slip']>5 and x['depth']<.58
        return ('tighten' if late and g<1.72 else 'repose'),failed
    lateral=any(j>=3 for j in failed)
    if x['depth']>.64 and g>1.15:
        return 'ease',failed
    if (not lateral or len(failed)==1) and g<1.72 and x['depth']<.54:
        return 'tighten',failed
    return 'repose',failed

def pressure(c,m,o,plan,kind,failed,known,history):
    x=history[-1];g=x['gain'];mode=x['mode'];n=c['paths']
    lo,hi=(max(.65,.60*g),g-.06) if kind=='ease' else (g+.06,min(1.9,g+.8))
    gains=np.linspace(lo,hi,n)
    start,ids,base,item,feas=plan
    q,dirs,_,touch,ok=item
    preds=critic.details([critic.features(m,c['_hand'],o,q,mode,float(v)) for v in gains],'v3')
    scores={};cost={};plans=[]
    for i,(v,p) in enumerate(zip(gains,preds)):
        cost[i]=failure.penalty(q,mode,float(v),known,history) if c.get('avoidFailures') else (0,None)
        b=p['branches']
        focus=np.mean([b[j] for j in failed]) if failed else min(b)
        scores[i]=float(6*p['hold']+12*p['strict']+p['hold']*(3*min(b)+3*focus)
                        -10*p['penetration']-.22*p['slipMM'])
        plans.append((scores[i]-cost[i][0],(start,ids,base,(q,dirs,i,touch,ok),feas)))
    log=[dict(stage=kind,count=n,gains=gains.tolist(),source=0,bestId=max(scores,key=scores.get))]
    return plans,{},cost,dict(enumerate(preds)),scores,log,False,gains

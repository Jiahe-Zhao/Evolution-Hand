from pathlib import Path
import sys,runpy,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/nov20/ax50_rl_latch16'))
from latch16_env import Latch16TactileEnv
from latch16_logic import evaluate_acceptance
import ax50_rigid.scenes as scenes
for side in ('left','right'):
    env=Latch16TactileEnv(side=side,randomize=False)
    h=env.h; advance=h.advance
    def audited(duration=.01,dt=.00025):
        return advance(duration,dt,substep_hook=env._audit_cb)
    h.advance=audited
    create=scenes.create;scenes.create=lambda *a,**k:h
    sys.argv=['run.py','--side',side,'--mode','hand','--label','audited_fix_20261204']
    runpy.run_path(str(ROOT/'scripts/rigid_latch16/run.py'),run_name='__main__')
    scenes.create=create
    s=env._audit_stats.numpy();q=h.state.joint_q.numpy()
    import numpy as np
    verdict=evaluate_acceptance(finite=env._audit_bad.numpy()[0]==0,max_penetration_mm=float(s[0]),max_self_contact_N=float(s[1]),unlocked_ever=bool(env._audit_flags.numpy()[0]),pre_unlock_max_lid_deg=float(s[3]),hold_steps=int((float(s[5])+1e-6)/.02),lid_deg=float(np.rad2deg(q[h.lid_q])))
    result=dict(side=side,stats=s.tolist(),verdict=verdict)
    p=ROOT/'docs/evidence/latch16_fix_20261204';p.mkdir(parents=True,exist_ok=True)
    (p/(side+'_positive_substeps.json')).write_text(json.dumps(result,indent=2))
    print('AUDITED_POSITIVE',json.dumps(result),flush=True)
    assert verdict['passed'],result

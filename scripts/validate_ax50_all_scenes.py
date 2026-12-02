#!/usr/bin/env python3
"""Real CPU/GPU scene integration checks, distinct from manipulation success."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/ax50_all_scenes';OUT.mkdir(parents=True,exist_ok=True)

def check(scene,side,device):
    from portable_runtime import bootstrap
    bootstrap()
    import numpy as np
    import newton,mujoco
    from ax50_rigid.scenes import create
    h=create(scene,side=side,wrist='six_axis',position=(.25,.25,.35),device=device)
    initial=h.state.body_q.numpy().copy();q0=h.observe()['joint_position'].copy()
    assert len(h.action_names)==27 and h.model.particle_count==0
    assert side in str(h.asset),str(h.asset)
    assert len(set(h.action_names))==27
    assert not any(str(n).rsplit('/',1)[-1].startswith('handgeom') for n in h.model.shape_label)
    assert h.observe()['scene']['id']==scene
    def finite():
        assert all(np.isfinite(getattr(h.state,k).numpy()).all() for k in ['joint_q','joint_qd','body_q','body_qd'])
        assert np.isfinite(h.tactile()['external_window_mean_force_on_body_N']).all()
    h.advance(.5);finite()
    reset_errors=[]
    def reset():
        h.reset();e=float(np.max(abs(h.state.body_q.numpy()-initial)));reset_errors.append(e);assert e<1e-6
        assert np.max(abs(h.tactile()['force_on_body_N']))==0
        assert np.max(abs(h.tactile()['external_window_mean_force_on_body_N']))==0
    reset()
    # Name-based canonical/native mapping for every hand action, not scene free joints.
    target=np.clip(q0+.005,h.action_lower,h.action_upper);h.set_targets(target)
    assert np.allclose(h.target.numpy()[h.action_indices],target*h.signs,atol=1e-7)
    motion=[]
    for k in range(6):
        for sign in (-1,1):
            reset();target=q0.copy();delta=(.004 if k<3 else .04)*sign;target[k]+=delta;h.set_targets(target);h.advance(.08);finite()
            actual=float(h.observe()['joint_position'][k]-q0[k]);assert actual*sign>abs(delta)*.1,(h.action_names[k],delta,actual)
            motion.append(dict(action=h.action_names[k],target_delta=delta,actual_delta=actual))
    reset();target=np.clip(q0+.02,h.action_lower,h.action_upper);target[:6]=q0[:6];h.set_targets(target);h.advance(.1);finite()
    assert np.max(abs(h.observe()['joint_position'][6:]-q0[6:]))>.001
    reset();h.advance(.01);finite();reset()
    m=h.rigid.mj_model
    # The screw's physical coupling must survive the object import.
    if scene=='ax50-15':assert m.neq>=1,'screw equality lost'
    # Generic object models must keep every declared non-hand body.
    asset_audit=getattr(h,'asset_audit',None)
    if asset_audit:
        assert set(asset_audit['object_bodies'])<=set(h.body_names_all)
    return dict(scene=scene,side=side,device=device,passed=True,actions=len(h.action_names),action_names=h.action_names,hand_asset=str(h.asset.relative_to(ROOT)),hand_bodies=h.hand_body_count,total_bodies=h.model.body_count,object_bodies=h.observe()['objects']['body_names'],particles=h.model.particle_count,reset_max_error=max(reset_errors),motion=motion,native_equality_count=m.neq,asset_audit=asset_audit,scope='loading, finite physics, canonical actions, wrist +/- response, finger response, tactile data and reset; no task success claim')

def main():
    p=argparse.ArgumentParser();p.add_argument('--scene');p.add_argument('--side',default='left',choices=['left','right']);p.add_argument('--device',default='cuda:0');p.add_argument('--only',nargs='*');a=p.parse_args()
    if a.scene:
        r=check(a.scene,a.side,a.device);(OUT/(a.scene+'_'+a.side+'.json')).write_text(json.dumps(r,indent=2));print('PASS',a.scene,a.side,flush=True);return
    results=[]
    for number in (a.only or [f'{i:02d}' for i in range(1,23)]):
        scene='ax50-'+number
        for side in ['left','right']:
            start=time.monotonic();log=OUT/(scene+'_'+side+'.log')
            with log.open('w') as f:
                try:rc=subprocess.run([sys.executable,__file__,'--scene',scene,'--side',side,'--device',a.device],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=240,env=dict(os.environ,OMP_NUM_THREADS='1')).returncode
                except subprocess.TimeoutExpired:rc=124
            row=dict(scene=scene,side=side,passed=rc==0,returncode=rc,seconds=round(time.monotonic()-start,2));results.append(row);print(json.dumps(row),flush=True)
            (OUT/'summary.json').write_text(json.dumps(dict(passed=all(x['passed'] for x in results),complete=len(results)==44,cases=results),indent=2))
    if not all(x['passed'] for x in results):raise SystemExit(1)
if __name__=='__main__':main()

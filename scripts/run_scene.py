#!/usr/bin/env python3
"""Run a registered Newton scene without experiment-machine paths."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def smoke(spec,side,steps,physics="rigid",device="cuda:0",scene=None):
    from portable_runtime import bootstrap
    bootstrap()
    import numpy as np
    import newton
    if spec['backend'] in ('ax50_soft','ax50_rigid') and physics=='rigid':
        from ax50_rigid.scenes import create
        kwargs=dict(side=side,wrist='six_axis',device=device,gravity=(0,0,-9.81))
        if scene!='ax50-05':kwargs['position']=(.25,.25,.35)
        hand=create(scene,**kwargs)
        initial=hand.state.body_q.numpy().copy()
        hand.advance(steps*.00025,dt=.00025)
        arrays=['joint_q','joint_qd','body_q','body_qd']
        finite=all(np.isfinite(getattr(hand.state,n).numpy()).all() for n in arrays)
        assert finite,'Nonfinite physics state'
        assert hand.model.particle_count==0
        tactile=hand.tactile()
        assert np.isfinite(tactile['force_on_body_N']).all()
        hand.reset()
        reset_error=float(np.max(np.abs(hand.state.body_q.numpy()-initial)))
        assert reset_error<1e-6
        assert hand.tactile()['sum_force_magnitudes_N'].sum()==0
        hand.advance(.002)
        assert all(np.isfinite(getattr(hand.state,n).numpy()).all() for n in arrays)
        return dict(physics='rigid_tactile',finite=True,reset_max_error=reset_error,
                    bodies=hand.model.body_count,dofs=hand.model.joint_dof_count,
                    actions=len(hand.action_names),particles=0,side=side,steps=steps,dt=.00025)
    if spec['backend']=='ax50_rigid' and not spec.get('supports_soft'):raise ValueError('This scene has only the current rigid AX50 adapter')
    if spec['backend']=='ax50_soft' or spec.get('supports_soft'):
        sys.path.insert(0,str(ROOT/spec['module_dir']))
        module=importlib.import_module(spec['module'])
        cls=getattr(module,spec['class'])
        kwargs={'side':side,'wrist':'six_axis','position':(.25,.25,.35),'gravity':(0,0,-9.81)}
        if spec['module']=='strike_runtime':
            kwargs.update(position=module.MOUNT,orientation=module.HAND_ROT.as_quat())
        hand=cls(**kwargs)
        initial=hand.state.body_q.numpy().copy()
        hand.advance(steps*.000125,dt=.000125)
        arrays=['joint_q','joint_qd','body_q','body_qd','particle_q','particle_qd']
        finite=all(np.isfinite(getattr(hand.state,n).numpy()).all() for n in arrays)
        assert finite,'Nonfinite physics state'
        hand.reset()
        reset_error=float(np.max(np.abs(hand.state.body_q.numpy()-initial)))
        assert reset_error<1e-6,('Reset state mismatch',reset_error)
        hand.advance(.00025,dt=.000125)
        assert all(np.isfinite(getattr(hand.state,n).numpy()).all() for n in arrays)
        return {'finite':finite,'reset_max_error':reset_error,'bodies':hand.model.body_count,'dofs':hand.model.joint_dof_count,'side':side,'steps':steps,'dt':.000125}
    builder=newton.ModelBuilder()
    builder.add_mjcf(str(ROOT/spec['xml']),collapse_fixed_joints=False)
    model=builder.finalize(device='cpu');state=model.state();next_state=model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    solver=newton.solvers.SolverMuJoCo(model,use_mujoco_cpu=True,iterations=40,nconmax=8192,njmax=8192)
    control=model.control()
    for _ in range(steps):
        state.clear_forces();solver.step(state,next_state,control,None,1/480);state,next_state=next_state,state
        assert all(np.isfinite(getattr(state,n).numpy()).all() for n in ['joint_q','joint_qd','body_q','body_qd']), 'Nonfinite physics state'
    return {'finite':True,'bodies':model.body_count,'dofs':model.joint_dof_count,'steps':steps,'dt':1/480}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',nargs='?');p.add_argument('--list',action='store_true')
    p.add_argument('--mode',choices=['smoke','demo'],default='smoke')
    p.add_argument('--side',choices=['left','right'],default='left')
    p.add_argument('--steps',type=int,help='Default: 24 legacy, 2000 AX50 rigid, or 400 soft steps.')
    p.add_argument('--physics',choices=['rigid','soft'],default='rigid',help='AX50 physics; soft retains the original runtime.')
    p.add_argument('--device',default='cuda:0',help='AX50 rigid supports cpu and cuda:0.')
    p.add_argument('--result',type=Path)
    a=p.parse_args();specs=json.loads((ROOT/'configs/newton_scenes.json').read_text())
    if a.list:
        for key,spec in specs.items():
            available=spec['backend']!='ax50_rigid' or a.physics=='rigid' or spec.get('supports_soft',False)
            if available:print(key,spec['name'],('ax50_'+a.physics) if spec['backend'].startswith('ax50_') else spec['backend'])
        return
    if a.scene not in specs:p.error('Select a scene listed by --list')
    spec=specs[a.scene]
    if a.steps is None:a.steps=(400 if a.physics=='soft' else 2000) if spec['backend'] in ('ax50_soft','ax50_rigid') else 24
    if a.steps<1:p.error('--steps must be positive')
    if a.mode=='demo':
        if 'command' not in spec:p.error('This AX50 adapter exposes --mode smoke; task-specific controllers remain research scripts.')
        env=dict(os.environ,**spec.get('env',{}));env.setdefault('MUJOCO_GL','egl')
        command=[sys.executable,str(ROOT/spec['command'][0]),*spec['command'][1:]]
        subprocess.run(command,cwd=ROOT,env=env,check=True)
        return
    result={'scene':a.scene,'name':spec['name'],'scope':'dependency/loading/short physics smoke; not task success certification',**smoke(spec,a.side,a.steps,a.physics,a.device,a.scene),'passed':True}
    out=a.result or ROOT/'outputs/portable_validation'/f'{a.scene}_{a.side}.json'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()

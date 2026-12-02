#!/usr/bin/env python3
"""Check imported screw coupling and restored script-authored return springs."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from portable_runtime import bootstrap
bootstrap()
import numpy as np,newton,warp as wp
from ax50_rigid.scenes import create
rows=[]
for scene in ['01','15','20','22']:
 h=create(scene,side='left',device='cuda:0',position=(.25,.25,.35));row=dict(scene=scene)
 m=h.rigid.mj_model;mapping=h.rigid.mjc_geom_to_newton_shape.numpy()[0];sb=h.model.shape_body.numpy()[mapping];hg=(sb>=0)&(sb<h.hand_body_count);og=~hg
 cross=(m.geom_contype[hg,None]&m.geom_conaffinity[None,og])|(m.geom_conaffinity[hg,None]&m.geom_contype[None,og])
 row['hand_object_collision_pairs_enabled']=int(np.count_nonzero(cross));assert row['hand_object_collision_pairs_enabled']>0
 if scene=='01':
  names=h.observe()['objects']['static']['shape_names'];assert any(n.rsplit('/',1)[-1]=='branch' for n in names);row['static_branch_observed']=True
 if scene=='15':
  assert m.neq==1;row['screw_equality_data']=m.eq_data.tolist();assert np.any(np.isclose(abs(m.eq_data),3590.3916041026205,rtol=1e-5))
 if scene in ('20','22'):
  qi=h.spring_q.numpy();di=h.spring_d.numpy();q=h.state.joint_q.numpy();q[qi]=.002;h.state.joint_q.assign(q);newton.eval_fk(h.model,h.state.joint_q,h.state.joint_qd,h.state)
  h.control.joint_f.zero_();h.rigid_passive(.00025);actual=h.control.joint_f.numpy()[di];expected=-.002*(130 if scene=='20' else 90);assert np.allclose(actual,expected,atol=1e-6)
  h.advance(.01);after=h.state.joint_q.numpy()[qi];assert np.all(after<.002) and np.isfinite(after).all()
  row.update(initial_displacement_m=.002,restoring_force_N=actual.tolist(),after_10ms_m=after.tolist())
  h.reset();assert np.allclose(h.state.joint_q.numpy()[qi],0,atol=1e-7);row['spring_reset']=True
 row['passed']=True;rows.append(row);print(row,flush=True)
out=ROOT/'outputs/ax50_all_scenes/mechanisms.json';out.write_text(json.dumps(dict(passed=True,cases=rows),indent=2))

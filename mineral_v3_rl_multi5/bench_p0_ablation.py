import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import json, sys, time, numpy as np, torch
import env_multi5_gpu_v4 as ev4
from env_multi5_gpu_v4 import MineralV3Multi5GPUEnv
from train_ppo_multi5 import ActorCritic
import mujoco, newton, warp as wp

PROXIMAL_EXCLUDES = [
    ('link_2_0', 'link_1_0'),
    ('link_2_0', 'link_1_1'),
    ('link_2_0', 'link_3_0'),
    ('link_2_1', 'link_3_0'),
    ('link_3_0', 'link_1_0'),
]
TIP_KEYS = ('link_1_2', 'link_2_2', 'link_2_3', 'link_3_2', 'link_3_3', 'link_4_2', 'link_4_3', 'link_5_2', 'link_5_3')


def make_env(scene_name, flags, num_envs=32, seed=104):
    """flags: set of {'p0_1_solref', 'p0_2_fric', 'p0_3_damp', 'p0_3_solver', 'p0_4_excl'}"""
    orig_build = ev4._build_template
    orig_solver_cls = newton.solvers.SolverMuJoCo

    def patched_build(*args, **kwargs):
        b, h_meta, meta = orig_build(*args, **kwargs)
        if 'p0_4_excl' in flags:
            s_labels = [str(x) for x in b.shape_label]
            existing = set(b._shape_collision_filter_pairs)
            for k1, k2 in PROXIMAL_EXCLUDES:
                ids1 = [i for i, n in enumerate(s_labels) if k1 in n]
                ids2 = [i for i, n in enumerate(s_labels) if k2 in n]
                for i1 in ids1:
                    for i2 in ids2:
                        if i1 != i2:
                            pair = (min(i1, i2), max(i1, i2))
                            if pair not in existing:
                                b._shape_collision_filter_pairs.append(pair)
                                existing.add(pair)
        return b, h_meta, meta

    class PatchedSolver(orig_solver_cls):
        def __init__(self, *args, **kwargs):
            if 'p0_3_solver' in flags:
                kwargs['iterations'] = 20
                kwargs['impratio'] = 5.0
                kwargs['ls_iterations'] = 30
            super().__init__(*args, **kwargs)

    ev4._build_template = patched_build
    newton.solvers.SolverMuJoCo = PatchedSolver
    try:
        extra = dict(rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015) if scene_name == 'pebble07' else {}
        env = MineralV3Multi5GPUEnv(scene_name, num_envs=num_envs, seed=seed, **extra)
    finally:
        ev4._build_template = orig_build
        newton.solvers.SolverMuJoCo = orig_solver_cls

    m = env.solver.mj_model
    mw = env.solver.mjw_model

    if 'p0_1_solref' in flags or 'p0_2_fric' in flags:
        solref_np = mw.geom_solref.numpy()
        solimp_np = mw.geom_solimp.numpy()
        fric_np = mw.geom_friction.numpy()
        condim_np = mw.geom_condim.numpy()
        for g in range(m.ngeom):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if 'rigid_skin' in gname or 'link_' in gname:
                if 'p0_1_solref' in flags:
                    if solref_np.ndim == 3:
                        solref_np[:, g, :] = [0.008, 1.0]
                        solimp_np[:, g, :] = [0.95, 0.99, 0.001, 0.5, 2.0]
                    else:
                        solref_np[g, :] = [0.008, 1.0]
                        solimp_np[g, :] = [0.95, 0.99, 0.001, 0.5, 2.0]
                if 'p0_2_fric' in flags and any(tk in gname for tk in TIP_KEYS):
                    if fric_np.ndim == 3:
                        fric_np[:, g, :] = [0.9, 0.008, 0.001]
                    else:
                        fric_np[g, :] = [0.9, 0.008, 0.001]
                    if condim_np.ndim == 2:
                        condim_np[:, g] = 4
                    else:
                        condim_np[g] = 4
        if 'p0_1_solref' in flags:
            mw.geom_solref.assign(wp.array(solref_np, dtype=mw.geom_solref.dtype, device=mw.geom_solref.device))
            mw.geom_solimp.assign(wp.array(solimp_np, dtype=mw.geom_solimp.dtype, device=mw.geom_solimp.device))
        if 'p0_2_fric' in flags:
            mw.geom_friction.assign(wp.array(fric_np, dtype=mw.geom_friction.dtype, device=mw.geom_friction.device))
            mw.geom_condim.assign(wp.array(condim_np, dtype=mw.geom_condim.dtype, device=mw.geom_condim.device))

    if 'p0_3_damp' in flags:
        damp_np = mw.dof_damping.numpy()
        arm_np = mw.dof_armature.numpy()
        for j in range(6, env.hand_dof_count):
            if damp_np.ndim == 2:
                damp_np[:, j] = np.maximum(damp_np[:, j], 0.03)
                arm_np[:, j] = np.maximum(arm_np[:, j], 0.0005)
            else:
                damp_np[j] = max(damp_np[j], 0.03)
                arm_np[j] = max(arm_np[j], 0.0005)
        mw.dof_damping.assign(wp.array(damp_np, dtype=mw.dof_damping.dtype, device=mw.dof_damping.device))
        mw.dof_armature.assign(wp.array(arm_np, dtype=mw.dof_armature.dtype, device=mw.dof_armature.device))

    return env


def bench_pebble07(label, flags):
    N = 32
    cand = json.loads(open(f'{_ROOT}/assets/rigid_pebble_1130/candidate.json').read())
    env = make_env('pebble07', flags, num_envs=N, seed=104)
    q_base = env.init_q_single.clone()
    env.q_view[0] = q_base
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    B = np.zeros((3, 3), dtype=np.float64)
    p0 = env.bq_view[0, env.idx_tip, :3].cpu().numpy().copy()
    for axis in range(3):
        env.q_view[0] = q_base
        env.q_view[0, env.action_indices[axis]] += 0.01 * env.signs[axis]
        newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
        B[:, axis] = (env.bq_view[0, env.idx_tip, :3].cpu().numpy() - p0) / 0.01
    B_inv = np.linalg.inv(B)

    preshape = np.zeros(env.n_all_act, dtype=np.float32)
    for jn, jv in zip(cand['joint_names'], cand['joint_values']):
        if jn in env.action_names:
            preshape[env.action_names.index(jn)] = jv
    env.q_view[0] = q_base
    env.q_view[0, env.action_indices] = torch.tensor(preshape, device='cuda:0') * env.signs
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    mid_pre = 0.5 * (env.bq_view[0, env.thumb_tip, :3] + env.bq_view[0, env.idx_tip, :3]).cpu().numpy()
    d_to_item = env.init_key_pos[0].cpu().numpy() - mid_pre

    w_above = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.028]))
    w_grasp = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.015]))
    w_lift  = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.055]))

    sc = 0.55
    close_pose = preshape.copy()
    close_pose[env.action_names.index('digit_2_flex_1')] += 0.55 * sc
    close_pose[env.action_names.index('digit_2_flex_2')] += 0.75 * sc
    close_pose[env.action_names.index('digit_1_flex_1')] += 0.50 * sc
    close_pose[env.action_names.index('digit_1_flex_2')] += 0.50 * sc
    close_pose[env.action_names.index('arch_1')] += 0.15 * sc

    env.reset_all()
    indep_np = env.indep_idx.cpu().numpy()
    max_lift = torch.zeros(N, device='cuda:0')
    t0 = time.perf_counter()
    for step in range(110):
        tgt = preshape.copy()
        if step < 20:
            u = (step + 1) / 20.0; tgt *= u; tgt[:3] = w_above * u
        elif step < 40:
            u = (step - 19) / 20.0; tgt[:3] = w_above + (w_grasp - w_above) * u
        elif step < 65:
            u = (step - 39) / 25.0; tgt = preshape + (close_pose - preshape) * u; tgt[:3] = w_grasp
        else:
            u = min(1.0, (step - 64) / 40.0); tgt = close_pose.copy(); tgt[:3] = w_grasp + (w_lift - w_grasp) * u
        tgt_indep = torch.tensor(tgt[indep_np], dtype=torch.float32, device='cuda:0').unsqueeze(0).expand(N, -1)
        q_can = (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)
        env.step(act)
        cur_lift = (env.bq_view[:, env.body_ids['item'], 2] - env.init_key_pos[0, 2]) * 1000.0
        max_lift = torch.maximum(max_lift, cur_lift)
    dt = time.perf_counter() - t0
    sr = max_lift >= 12.0
    pen = env.ep_max_pen_mm
    slf = env.ep_max_self_n
    pp = sr & (pen < 0.80) & (slf < 1.00)
    fin = torch.isfinite(env.q_view).all().item()
    print(f'[ABL pebble07 | {label:14s}] fin={str(fin):5s} | SR={sr.float().mean()*100:5.1f}% | PASS={pp.float().mean()*100:5.1f}% | lift={max_lift.mean():5.1f}mm | pen={pen.mean():.2f}mm | self={slf.mean():.2f}N | t={dt:.2f}s', flush=True)
    del env; torch.cuda.empty_cache()

for label, fl in [
    ('baseline',     set()),
    ('+p0_1_solref', {'p0_1_solref'}),
    ('+p0_2_fric',   {'p0_2_fric'}),
    ('+p0_3_damp',   {'p0_3_damp'}),
    ('+p0_3_solver', {'p0_3_solver'}),
    ('+p0_4_excl',   {'p0_4_excl'}),
    ('p0_1234_all',  {'p0_1_solref', 'p0_2_fric', 'p0_3_damp', 'p0_3_solver', 'p0_4_excl'}),
]:
    bench_pebble07(label, fl)

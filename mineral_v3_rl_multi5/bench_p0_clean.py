import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import json, sys, time, numpy as np, torch
from bench_p0_ablation import make_env
from train_ppo_multi5 import ActorCritic
import newton, warp as wp


def test_pebble07(label, flags, z_off=0.015, sc=0.55):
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
    w_grasp = B_inv @ (d_to_item + np.array([0.0, 0.0, z_off]))
    w_lift  = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.055]))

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
    print(f'[CLEAN pebble07 | {label:16s}] SR={sr.float().mean()*100:5.1f}% | PASS={pp.float().mean()*100:5.1f}% | lift={max_lift.mean():5.1f}mm | pen={pen.mean():.2f}mm | self={slf.mean():.2f}N | t={dt:.2f}s', flush=True)
    del env; torch.cuda.empty_cache()


def test_ppo(scene_name, ckpt_path, label, flags):
    N = 32
    env = make_env(scene_name, flags, num_envs=N, seed=999)
    ckpt = torch.load(ckpt_path, map_location='cuda:0', weights_only=False)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ckpt['model'])
    ac.eval()
    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    sr = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    pp = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    pen = torch.zeros(N, device='cuda:0')
    slf = torch.zeros(N, device='cuda:0')
    t0 = time.perf_counter()
    for _ in range(env.max_steps):
        with torch.no_grad():
            act = torch.clamp(ac.act_deterministic(obs), -1.0, 1.0)
        prev = fin.clone()
        obs, _, term, trunc, ex = env.step(act)
        if ex:
            for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                if not prev[eid]:
                    fin[eid] = True
                    sr[eid] = ex['ep_success'][ki] > 0.5
                    pp[eid] = ex['ep_phys_pass'][ki] > 0.5
                    pen[eid] = ex['ep_max_pen_mm'][ki]
                    slf[eid] = ex['ep_max_self_n'][ki]
        if fin.all():
            break
    dt = time.perf_counter() - t0
    pen = torch.where(fin, pen, env.ep_max_pen_mm)
    slf = torch.where(fin, slf, env.ep_max_self_n)
    print(f'[CLEAN {scene_name:8s} | {label:16s}] SR={sr.float().mean()*100:5.1f}% | PASS={pp.float().mean()*100:5.1f}% | pen={pen.mean():.3f}mm | self={slf.mean():.3f}N | t={dt:.2f}s', flush=True)
    del env; torch.cuda.empty_cache()


def test_stack09(label, flags):
    N = 32
    env = make_env('stack09', flags, num_envs=N, seed=42)
    env.reset_all()
    nan_steps = 0
    for _ in range(60):
        act = torch.randn(N, env.act_dim, device='cuda:0').clamp(-0.5, 0.5)
        env.step(act)
        if not torch.isfinite(env.q_view).all():
            nan_steps += 1
    print(f'[CLEAN stack09  | {label:16s}] NaN_steps={nan_steps}/60 | finite={torch.isfinite(env.q_view).all().item()}', flush=True)
    del env; torch.cuda.empty_cache()


P0_DAMP_SOLV = {'p0_3_damp', 'p0_3_solver'}
P0_CLEAN = {'p0_3_damp', 'p0_3_solver', 'p0_4_excl'}
P0_CLEAN_SOLREF = {'p0_1_solref', 'p0_3_damp', 'p0_3_solver', 'p0_4_excl'}

for lbl, fl in [
    ('baseline',        set()),
    ('damp+solver',     P0_DAMP_SOLV),
    ('damp+solv+excl',  P0_CLEAN),
    ('all_no_condim4',  P0_CLEAN_SOLREF),
]:
    test_pebble07(lbl, fl)

# Also test slightly higher sc=0.70 on damp+solv+excl
test_pebble07('d+s+e (sc=0.70)', P0_CLEAN, sc=0.70)
test_pebble07('all_no4 (sc=0.70)', P0_CLEAN_SOLREF, sc=0.70)

for lbl, fl in [('baseline', set()), ('damp+solv+excl', P0_CLEAN), ('all_no_condim4', P0_CLEAN_SOLREF)]:
    test_ppo('keys17', f'{_DATA}/mineral_v3_rl_multi5/runs_v5/keys17/ckpt_best.pt', lbl, fl)
    test_ppo('handle13', f'{_DATA}/mineral_v3_rl_multi5/runs_v3/handle13/ckpt_best.pt', lbl, fl)
    test_stack09(lbl, fl)

"""Demo-Guided PPO (BC Warm-Start + DAPG/PPO) for AX50 RigidTactile Scene 16 (Latch Open).

Correctness fixes over the reviewed baseline:
* stored actions are the raw Normal samples; log probabilities match them and
  clipping happens only when executing in the environment;
* unlock reward is a one-shot event, the persistent ever-unlocked bonus is gone;
* rollout returns accumulate across iterations;
* truncation bootstraps from the terminal observation;
* best checkpoints are chosen by a frozen fixed-seed independent evaluation.
"""
import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
for _p in (SCRIPT_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from latch16_eval import (  # noqa: E402
    ActorCritic,
    evaluate_policy,
    save_policy_checkpoint,
)
from latch16_logic import build_eval_configs  # noqa: E402

DEFAULT_OUT_DIR = ROOT / 'outputs/nov20/ax50_rl_latch16_fixed_20261204'


def env_worker(conn, worker_id, use_tactile, rand_xyz_m, seed, max_steps, device='cuda:0'):
    from latch16_env import Latch16TactileEnv
    env = Latch16TactileEnv(
        side='left',
        device=device,
        control_dt=0.02,
        sim_dt=0.00025,
        max_steps=max_steps,
        use_tactile=use_tactile,
        randomize=True,
        rand_xyz_m=rand_xyz_m,
        rand_rot_rad=0.03,
        rand_finger_rad=0.04,
        rand_mu_range=(0.65, 1.05),
        seed=seed + worker_id * 997,
    )
    obs = env.reset()
    conn.send(obs)
    while True:
        cmd, data = conn.recv()
        if cmd == 'step':
            next_obs, rew, done, info = env.step(data)
            truncated = bool(info.get('truncated', False))
            ep_info = None
            term_obs = next_obs
            if done:
                ep_info = {
                    'success': bool(info.get('success', False)),
                    'task_success': bool(info.get('task_success', False)),
                    'physical_ok': bool(info.get('physical_ok', True)),
                    'unlocked_ever': bool(info.get('unlocked_ever', False)),
                    'unlocked_event': bool(info.get('unlocked_event', False)),
                    'bolt_mm': float(info.get('bolt_mm', 0.0)),
                    'lid_deg': float(info.get('lid_deg', 0.0)),
                    'steps': int(info.get('step', 0)),
                    'timeout': bool(info.get('timeout', False)),
                    'max_penetration_mm': float(info.get('max_penetration_mm', 0.0)),
                    'max_self_contact_N': float(info.get('max_self_contact_N', 0.0)),
                    'reasons': list((info.get('acceptance') or {}).get('reasons', [])),
                }
                next_obs = env.reset()
            conn.send((next_obs, rew, done, ep_info, term_obs, truncated))
        elif cmd == 'reset':
            obs = env.reset(randomize=data)
            conn.send(obs)
        elif cmd == 'close':
            conn.close()
            break


class VecLatch16:
    def __init__(self, n_envs, use_tactile=True, rand_xyz_m=0.015, seed=100, max_steps=260, device='cuda:0'):
        self.n_envs = n_envs
        ctx = mp.get_context('spawn')
        self.conns = []
        self.procs = []
        for i in range(n_envs):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(
                target=env_worker,
                args=(c_conn, i, use_tactile, rand_xyz_m, seed, max_steps, device),
            )
            p.start()
            self.conns.append(p_conn)
            self.procs.append(p)
        self.obs = np.stack([c.recv() for c in self.conns], axis=0)

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(('step', a))
        res = [c.recv() for c in self.conns]
        self.obs = np.stack([r[0] for r in res], axis=0)
        rews = np.asarray([r[1] for r in res], dtype=np.float32)
        dones = np.asarray([r[2] for r in res], dtype=np.bool_)
        infos = [r[3] for r in res]
        term_obs = np.stack([r[4] for r in res], axis=0)
        truncated = np.asarray([r[5] for r in res], dtype=np.bool_)
        return self.obs.copy(), rews, dones, infos, term_obs, truncated

    def reset_all(self, randomize=True):
        for c in self.conns:
            c.send(('reset', randomize))
        self.obs = np.stack([c.recv() for c in self.conns], axis=0)
        return self.obs.copy()

    def close(self):
        for c in self.conns:
            try:
                c.send(('close', None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


def plot_curves(history, out_png, tag):
    if not history:
        return
    iters = [h['iter'] for h in history]
    sr = [h['success_rate'] * 100.0 for h in history]
    ur = [h['unlock_rate'] * 100.0 for h in history]
    rew = [h['mean_ep_return'] for h in history]
    lid = [h['mean_end_lid_deg'] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=130)
    fig.suptitle(f'AX50 RigidTactile Scene 16 — Demo-Guided PPO ({tag})', fontsize=11, fontweight='bold')

    axes[0, 0].plot(iters, sr, 'g-o', ms=3, lw=1.8, label='Train success (%)')
    axes[0, 0].plot(iters, ur, 'b--', lw=1.3, label='Train unlock (%)')
    eval_pts = [(h['iter'], h['eval_success_rate'] * 100.0) for h in history if h.get('eval_success_rate') is not None]
    if eval_pts:
        axes[0, 0].plot([p[0] for p in eval_pts], [p[1] for p in eval_pts], 'm-s', ms=3, lw=1.5, label='Frozen eval success (%)')
    axes[0, 0].set_ylim(-5, 105)
    axes[0, 0].set_ylabel('Rate (%)')
    axes[0, 0].set_title('Success & Unlock Rate (Randomized Initial Poses + Friction)')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(iters, rew, color='#d95f02', lw=1.8)
    axes[0, 1].set_ylabel('Mean Episode Return')
    axes[0, 1].set_title('Episode Return (cross-iteration episodes counted)')
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(iters, lid, color='#7570b3', lw=1.8)
    axes[1, 0].axhline(60.0, color='green', ls='--', lw=1.0, label='60 deg gate')
    axes[1, 0].set_xlabel('PPO Iteration')
    axes[1, 0].set_ylabel('End Lid Angle (deg)')
    axes[1, 0].set_title('Mean End Lid Angle')
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(iters, [h['bc_loss'] for h in history], color='#e7298a', lw=1.5, label='DAPG BC loss')
    axes[1, 1].plot(iters, [h['lambda_bc'] for h in history], color='gray', ls=':', lw=1.2, label='lambda_bc')
    axes[1, 1].set_xlabel('PPO Iteration')
    axes[1, 1].set_ylabel('Loss / Weight')
    axes[1, 1].set_title('DAPG Auxiliary Loss & Decay')
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='tactile_dapg_fixed_v1')
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    ap.add_argument('--demos', default=None, help='demo npz; defaults to <out-dir>/demos_latch16.npz')
    ap.add_argument('--no-tactile', action='store_true')
    ap.add_argument('--n-envs', type=int, default=6)
    ap.add_argument('--rollout-steps', type=int, default=260)
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--bc-epochs', type=int, default=120)
    ap.add_argument('--rand-xyz-mm', type=float, default=15.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-steps', type=int, default=260)
    ap.add_argument('--eval-episodes', type=int, default=8)
    ap.add_argument('--eval-interval', type=int, default=1)
    ap.add_argument('--eval-seed', type=int, default=12345)
    ap.add_argument('--eval-rand-xyz-mm', type=float, default=15.0)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    run_dir = out_dir / args.tag
    if not args.overwrite:
        existing = [p for p in (run_dir / 'best_policy.pt', run_dir / 'final_policy.pt', run_dir / 'bc_init.pt') if p.exists()]
        if existing:
            raise SystemExit(f'refusing to overwrite existing checkpoints in {run_dir}: {[p.name for p in existing]} (pass --overwrite)')
    run_dir.mkdir(parents=True, exist_ok=True)

    demos_path = Path(args.demos) if args.demos else out_dir / 'demos_latch16.npz'
    if not demos_path.exists():
        raise SystemExit(f'demo file not found: {demos_path} (collect with collect_demos.py or pass --demos)')

    use_tactile = not args.no_tactile
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    env_device = args.device

    # Load verified demos
    d = np.load(demos_path)
    demo_obs = d['obs'].astype(np.float32).copy()
    demo_act_raw = d['act'].astype(np.float32).copy()
    ep_lens = d['ep_lens']

    act_scale = np.full(27, 0.35, dtype=np.float32)
    act_scale[0:3] = 0.025
    act_scale[3:6] = 0.04
    demo_act = np.zeros_like(demo_act_raw)
    off = 0
    for L in ep_lens:
        q_ep = demo_obs[off:off + L, :27]
        a_ep = demo_act_raw[off:off + L]
        for i in range(L):
            j = min(i + 4, L - 1)
            a_la = np.clip((q_ep[j] - q_ep[i]) / act_scale, -1.0, 1.0)
            demo_act[off + i] = np.clip(0.5 * a_ep[min(i + 2, L - 1)] + 0.5 * a_la, -1.0, 1.0)
        off += L

    # Mask prev_act [85:112] to prevent BC causal confusion
    demo_obs[:, 85:112] = 0.0
    if not use_tactile:
        demo_obs[:, -32:] = 0.0

    obs_dim = demo_obs.shape[1]
    act_dim = demo_act.shape[1]

    # Fit observation normalization on demos (frozen cleanly for stable BC -> PPO transfer)
    obs_mean = demo_obs.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(demo_obs.std(axis=0), 1e-2).astype(np.float32)

    def norm_obs_np(x):
        xc = np.array(x, dtype=np.float32, copy=True)
        xc[..., 85:112] = 0.0
        if not use_tactile:
            xc[..., -32:] = 0.0
        return np.clip((xc - obs_mean) / obs_std, -8.0, 8.0)

    demo_obs_n = torch.tensor(norm_obs_np(demo_obs), device=dev)
    demo_act_t = torch.tensor(demo_act, device=dev)

    policy = ActorCritic(obs_dim, act_dim, hidden=256, init_log_std=-2.8).to(dev)
    opt_bc = torch.optim.Adam(policy.actor.parameters(), lr=1e-3)

    # Phase 1: BC Warm-Start
    t0 = time.perf_counter()
    n_demo = len(demo_obs_n)
    bs = 256
    for ep in range(1, args.bc_epochs + 1):
        perm = torch.randperm(n_demo, device=dev)
        ep_loss = 0.0
        for i in range(0, n_demo, bs):
            idx = perm[i:i + bs]
            pred = policy.actor(demo_obs_n[idx] + 0.015 * torch.randn_like(demo_obs_n[idx]))
            loss = ((pred - demo_act_t[idx]) ** 2).mean()
            opt_bc.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
            opt_bc.step()
            ep_loss += float(loss.item()) * len(idx)
        if ep in (1, 30, 60, 120) or ep == args.bc_epochs:
            print(f'[BC] epoch={ep:3d}/{args.bc_epochs} mse={ep_loss / n_demo:.6f}', flush=True)

    # Evaluation env uses the exact same physics/acceptance as training.
    from latch16_env import Latch16TactileEnv
    eval_env = Latch16TactileEnv(
        side='left',
        device=env_device,
        control_dt=0.02,
        sim_dt=0.00025,
        max_steps=args.max_steps,
        use_tactile=use_tactile,
        randomize=False,
        rand_xyz_m=args.eval_rand_xyz_mm * 1e-3,
        rand_rot_rad=0.03,
        rand_finger_rad=0.04,
        rand_mu_range=(0.65, 1.05),
        seed=args.eval_seed,
    )
    eval_configs = build_eval_configs(
        seed=args.eval_seed,
        n=args.eval_episodes,
        rand_xyz_m=args.eval_rand_xyz_mm * 1e-3,
        rand_rot_rad=0.03,
        rand_finger_rad=0.04,
        mu_range=(0.65, 1.05),
        n_dof=eval_env.n_dof,
    )

    def run_eval():
        eval_policy = copy.deepcopy(policy)
        return evaluate_policy(
            eval_policy, eval_env, eval_configs, norm_obs_np,
            max_steps=args.max_steps, device=dev,
        )

    bc_eval = run_eval() if args.eval_episodes > 0 else None
    bc_meta = {
        'iter': 0,
        'eval_success_rate': None if bc_eval is None else bc_eval['success_rate'],
        'eval_episodes': 0 if bc_eval is None else bc_eval['episodes'],
        'eval_seed': args.eval_seed,
    }
    save_policy_checkpoint(
        run_dir / 'bc_init.pt', policy, obs_mean, obs_std, use_tactile,
        hidden=256, task='latch16', **bc_meta,
    )
    print(f'[BC] Warm-start finished in {time.perf_counter() - t0:.1f}s'
          + (f' eval_SR={bc_eval["success_rate"] * 100:.1f}%' if bc_eval else ''), flush=True)

    # Phase 2: Parallel DAPG / PPO Fine-Tuning
    vec = VecLatch16(
        n_envs=args.n_envs, use_tactile=use_tactile,
        rand_xyz_m=args.rand_xyz_mm * 1e-3, seed=args.seed, max_steps=args.max_steps,
        device=env_device,
    )
    opt = torch.optim.Adam(policy.parameters(), lr=8e-5)

    gamma = 0.99
    gae_lam = 0.95
    clip_eps = 0.20
    ppo_epochs = 6
    minibatch = 256
    T = args.rollout_steps
    N = args.n_envs

    history = []
    best_eval_sr = -1.0
    log_path = run_dir / 'train_log.jsonl'
    log_path.write_text('')
    last_eval_iter = -1

    # Kept outside the iteration loop so episodes spanning iterations are not truncated.
    cur_ret = np.zeros(N, dtype=np.float32)

    try:
        for it in range(1, args.iters + 1):
            t_it = time.perf_counter()
            buf_obs = np.zeros((T, N, obs_dim), dtype=np.float32)
            buf_act = np.zeros((T, N, act_dim), dtype=np.float32)
            buf_lp = np.zeros((T, N), dtype=np.float32)
            buf_rew = np.zeros((T, N), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)
            buf_val = np.zeros((T, N), dtype=np.float32)
            buf_term_v = np.zeros((T, N), dtype=np.float32)
            buf_trunc = np.zeros((T, N), dtype=np.float32)

            ep_returns = []
            ep_success = []
            ep_task = []
            ep_phys_fail = []
            ep_timeout = []
            ep_unlock = []
            ep_lids = []
            clip_fracs = []

            obs_cur = vec.obs.copy()
            for t in range(T):
                obs_n = norm_obs_np(obs_cur)
                with torch.no_grad():
                    ot = torch.tensor(obs_n, device=dev)
                    a_t, lp_t, v_t = policy.act(ot, deterministic=False)
                a_raw = a_t.cpu().numpy()
                a_exec = np.clip(a_raw, -1.0, 1.0)
                clip_fracs.append(float(np.mean(np.abs(a_raw) > 1.0)))
                next_obs, rews, dones, infos, term_obs, truncated = vec.step(a_exec)

                buf_obs[t] = obs_n
                buf_act[t] = a_raw
                buf_lp[t] = lp_t.cpu().numpy()
                buf_rew[t] = rews
                buf_done[t] = dones.astype(np.float32)
                buf_val[t] = v_t.cpu().numpy()
                buf_trunc[t] = truncated.astype(np.float32)
                if dones.any():
                    with torch.no_grad():
                        v_term = policy.critic(
                            torch.tensor(norm_obs_np(term_obs[dones]), device=dev)
                        ).squeeze(-1).cpu().numpy()
                    buf_term_v[t, dones] = v_term

                cur_ret += rews
                for ei, info in enumerate(infos):
                    if info is not None:
                        ep_returns.append(float(cur_ret[ei]))
                        ep_success.append(1.0 if info['success'] else 0.0)
                        ep_task.append(1.0 if info['task_success'] else 0.0)
                        ep_phys_fail.append(0.0 if info['physical_ok'] else 1.0)
                        ep_timeout.append(1.0 if info['timeout'] else 0.0)
                        ep_unlock.append(1.0 if info['unlocked_ever'] else 0.0)
                        ep_lids.append(float(info['lid_deg']))
                        cur_ret[ei] = 0.0
                obs_cur = next_obs

            with torch.no_grad():
                last_v = policy.critic(torch.tensor(norm_obs_np(obs_cur), device=dev)).squeeze(-1).cpu().numpy()

            # GAE with explicit truncation bootstrap from the terminal observation.
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done[t]
                next_v = last_v if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * (next_v * nonterm + buf_term_v[t] * buf_trunc[t]) - buf_val[t]
                last_gae = delta + gamma * gae_lam * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            b_obs = torch.tensor(buf_obs.reshape(-1, obs_dim), device=dev)
            b_act = torch.tensor(buf_act.reshape(-1, act_dim), device=dev)
            b_lp = torch.tensor(buf_lp.reshape(-1), device=dev)
            b_adv = torch.tensor(adv.reshape(-1), device=dev)
            b_ret = torch.tensor(ret.reshape(-1), device=dev)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            # Unchanged-policy consistency check: ratio must be exactly 1.
            with torch.no_grad():
                new_lp0, _ = policy.log_prob(b_obs, b_act)
                log_ratio = new_lp0 - b_lp
                log_ratio_max = float(log_ratio.abs().max().item())
                approx_kl = float(((torch.exp(log_ratio) - 1.0) - log_ratio).mean().item())

            # Decaying DAPG behavioral-cloning regularizer
            lambda_bc = 0.40 * (0.95 ** (it - 1))
            total_n = len(b_obs)
            last_bc_loss = 0.0
            last_grad_norm = 0.0

            for _ in range(ppo_epochs):
                perm = torch.randperm(total_n, device=dev)
                for i in range(0, total_n, minibatch):
                    idx = perm[i:i + minibatch]
                    mean, std, val = policy(b_obs[idx])
                    dist = Normal(mean, std)
                    new_lp = dist.log_prob(b_act[idx]).sum(-1)
                    ent = dist.entropy().sum(-1).mean()
                    ratio = torch.exp(new_lp - b_lp[idx])
                    s1 = ratio * b_adv[idx]
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]
                    pol_loss = -torch.min(s1, s2).mean()
                    val_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()

                    # DAPG demo batch
                    d_idx = torch.randint(0, n_demo, (minibatch,), device=dev)
                    bc_pred = policy.actor(demo_obs_n[d_idx])
                    bc_loss = ((bc_pred - demo_act_t[d_idx]) ** 2).mean()
                    last_bc_loss = float(bc_loss.item())

                    loss = pol_loss + 0.5 * val_loss - 0.002 * ent + lambda_bc * bc_loss
                    opt.zero_grad()
                    loss.backward()
                    last_grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
                    opt.step()

            with torch.no_grad():
                val_all = policy.critic(b_obs).squeeze(-1)
                value_loss = float(0.5 * ((val_all - b_ret) ** 2).mean().item())
                var_ret = float(b_ret.var(unbiased=False).item())
                explained_var = float(1.0 - (b_ret - val_all).var(unbiased=False).item() / max(var_ret, 1e-12))

            sr = float(np.mean(ep_success)) if ep_success else 0.0
            ur = float(np.mean(ep_unlock)) if ep_unlock else 0.0
            mr = float(np.mean(ep_returns)) if ep_returns else 0.0
            ml = float(np.mean(ep_lids)) if ep_lids else 0.0
            wall = time.perf_counter() - t_it

            eval_res = None
            if args.eval_episodes > 0 and (it % max(1, args.eval_interval) == 0 or it == args.iters):
                eval_res = run_eval()
                last_eval_iter = it
                if eval_res['success_rate'] > best_eval_sr + 1e-12:
                    best_eval_sr = float(eval_res['success_rate'])
                    save_policy_checkpoint(
                        run_dir / 'best_policy.pt', policy, obs_mean, obs_std, use_tactile,
                        hidden=256, task='latch16', iter=it,
                        eval_success_rate=float(eval_res['success_rate']),
                        eval_task_success_rate=float(eval_res['task_success_rate']),
                        eval_unlock_rate=float(eval_res['unlock_rate']),
                        eval_physical_fail_rate=float(eval_res['physical_fail_rate']),
                        eval_timeout_rate=float(eval_res['timeout_rate']),
                        eval_mean_return=float(eval_res['mean_return']),
                        eval_episodes=int(eval_res['episodes']),
                        eval_seed=int(args.eval_seed),
                    )

            row = {
                'iter': it,
                'episodes': len(ep_success),
                'success_rate': round(sr, 4),
                'task_success_rate': round(float(np.mean(ep_task)) if ep_task else 0.0, 4),
                'unlock_rate': round(ur, 4),
                'physical_fail_rate': round(float(np.mean(ep_phys_fail)) if ep_phys_fail else 0.0, 4),
                'timeout_rate': round(float(np.mean(ep_timeout)) if ep_timeout else 0.0, 4),
                'mean_ep_return': round(mr, 2),
                'mean_end_lid_deg': round(ml, 2),
                'bc_loss': round(last_bc_loss, 5),
                'lambda_bc': round(lambda_bc, 4),
                'std_mean': round(float(torch.exp(policy.log_std).mean().item()), 4),
                'clip_frac': round(float(np.mean(clip_fracs)) if clip_fracs else 0.0, 4),
                'log_ratio_max': round(log_ratio_max, 6),
                'approx_kl': round(approx_kl, 6),
                'value_loss': round(value_loss, 5),
                'explained_var': round(explained_var, 4),
                'grad_norm': round(last_grad_norm, 4),
                'eval_success_rate': None if eval_res is None else round(float(eval_res['success_rate']), 4),
                'eval_unlock_rate': None if eval_res is None else round(float(eval_res['unlock_rate']), 4),
                'eval_physical_fail_rate': None if eval_res is None else round(float(eval_res['physical_fail_rate']), 4),
                'eval_timeout_rate': None if eval_res is None else round(float(eval_res['timeout_rate']), 4),
                'eval_mean_return': None if eval_res is None else round(float(eval_res['mean_return']), 2),
                'eval_episodes': 0 if eval_res is None else int(eval_res['episodes']),
                'wall_s': round(wall, 1),
            }
            history.append(row)
            with log_path.open('a') as f:
                f.write(json.dumps(row) + '\n')
            eval_msg = ''
            if eval_res is not None:
                eval_msg = f' EVAL_SR={eval_res["success_rate"] * 100:5.1f}%'
            print(
                f'[PPO {it:2d}/{args.iters}] eps={len(ep_success):2d} SR={sr * 100:5.1f}%'
                f' UNLOCK={ur * 100:5.1f}% ret={mr:6.1f} lid={ml:5.1f}deg'
                f' bc={last_bc_loss:.5f} clip={row["clip_frac"]:.3f}'
                f' kl={approx_kl:.5f} lrmax={log_ratio_max:.2e}{eval_msg} wall={wall:.1f}s',
                flush=True,
            )

            if it % 5 == 0 or it == args.iters:
                plot_curves(history, run_dir / 'training_curves.png', args.tag)

        final_eval = history[-1].get('eval_success_rate') if history else None
        save_policy_checkpoint(
            run_dir / 'final_policy.pt', policy, obs_mean, obs_std, use_tactile,
            hidden=256, task='latch16', iter=args.iters,
            eval_success_rate=final_eval,
            eval_episodes=int(args.eval_episodes) if last_eval_iter == args.iters else 0,
            eval_seed=int(args.eval_seed),
        )
        print(f'[DONE] run_dir={run_dir} best_eval_sr={best_eval_sr:.4f}', flush=True)
    finally:
        vec.close()


if __name__ == '__main__':
    main()

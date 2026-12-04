"""Demo-Guided PPO (BC Warm-Start + DAPG/PPO) for AX50 RigidTactile Scene 16 (Latch Open)."""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = Path('/home/zjh/Evolution_PC/outputs/nov20/ax50_rl_latch16')


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_log_std=-1.8):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def forward(self, obs):
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.5, 0.2))
        val = self.critic(obs).squeeze(-1)
        return mean, std, val

    def act(self, obs, deterministic=False):
        mean, std, val = self.forward(obs)
        if deterministic:
            return mean, torch.zeros_like(val), val
        dist = Normal(mean, std)
        a = dist.sample()
        lp = dist.log_prob(a).sum(-1)
        return torch.clamp(a, -1.0, 1.0), lp, val


def env_worker(conn, worker_id, use_tactile, rand_xyz_m, seed):
    from latch16_env import Latch16TactileEnv
    env = Latch16TactileEnv(
        side='left',
        device='cuda:0',
        control_dt=0.02,
        sim_dt=0.00025,
        max_steps=260,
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
            ep_info = None
            if done:
                ep_info = {
                    'success': bool(info.get('success', False)),
                    'unlocked_ever': bool(info.get('unlocked_ever', False)),
                    'bolt_mm': float(info.get('bolt_mm', 0.0)),
                    'lid_deg': float(info.get('lid_deg', 0.0)),
                    'steps': int(info.get('step', 0)),
                }
                next_obs = env.reset()
            conn.send((next_obs, rew, done, ep_info))
        elif cmd == 'reset':
            obs = env.reset(randomize=data)
            conn.send(obs)
        elif cmd == 'close':
            conn.close()
            break


class VecLatch16:
    def __init__(self, n_envs, use_tactile=True, rand_xyz_m=0.015, seed=100):
        self.n_envs = n_envs
        ctx = mp.get_context('spawn')
        self.conns = []
        self.procs = []
        for i in range(n_envs):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(target=env_worker, args=(c_conn, i, use_tactile, rand_xyz_m, seed))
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
        return self.obs.copy(), rews, dones, infos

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

    axes[0, 0].plot(iters, sr, 'g-o', ms=3, lw=1.8, label='Success rate (%)')
    axes[0, 0].plot(iters, ur, 'b--', lw=1.3, label='Unlock rate (%)')
    axes[0, 0].set_ylim(-5, 105)
    axes[0, 0].set_ylabel('Rate (%)')
    axes[0, 0].set_title('Success & Unlock Rate (Randomized Initial Poses + Friction)')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(iters, rew, color='#d95f02', lw=1.8)
    axes[0, 1].set_ylabel('Mean Episode Return')
    axes[0, 1].set_title('Episode Return')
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
    ap.add_argument('--tag', default='tactile_dapg_v1')
    ap.add_argument('--no-tactile', action='store_true')
    ap.add_argument('--n-envs', type=int, default=6)
    ap.add_argument('--rollout-steps', type=int, default=260)
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--bc-epochs', type=int, default=120)
    ap.add_argument('--rand-xyz-mm', type=float, default=15.0)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    use_tactile = not args.no_tactile
    run_dir = OUT_DIR / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Load verified demos
    d = np.load(OUT_DIR / 'demos_latch16.npz')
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
    obs_mean_t = torch.tensor(obs_mean, device=dev)
    obs_std_t = torch.tensor(obs_std, device=dev)

    def norm_obs_np(x):
        xc = x.copy()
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

    torch.save({
        'model': policy.state_dict(),
        'obs_mean': obs_mean,
        'obs_std': obs_std,
        'use_tactile': use_tactile,
    }, run_dir / 'bc_init.pt')
    print(f'[BC] Warm-start finished in {time.perf_counter() - t0:.1f}s', flush=True)

    # Phase 2: Parallel DAPG / PPO Fine-Tuning
    vec = VecLatch16(n_envs=args.n_envs, use_tactile=use_tactile, rand_xyz_m=args.rand_xyz_mm * 1e-3, seed=args.seed)
    opt = torch.optim.Adam(policy.parameters(), lr=8e-5)

    gamma = 0.99
    gae_lam = 0.95
    clip_eps = 0.20
    ppo_epochs = 6
    minibatch = 256
    T = args.rollout_steps
    N = args.n_envs

    history = []
    best_sr = -1.0
    log_path = run_dir / 'train_log.jsonl'

    try:
        for it in range(1, args.iters + 1):
            t_it = time.perf_counter()
            buf_obs = np.zeros((T, N, obs_dim), dtype=np.float32)
            buf_act = np.zeros((T, N, act_dim), dtype=np.float32)
            buf_lp = np.zeros((T, N), dtype=np.float32)
            buf_rew = np.zeros((T, N), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)
            buf_val = np.zeros((T, N), dtype=np.float32)

            ep_returns = []
            ep_success = []
            ep_unlock = []
            ep_lids = []
            cur_ret = np.zeros(N, dtype=np.float32)

            obs_cur = vec.obs.copy()
            for t in range(T):
                obs_n = norm_obs_np(obs_cur)
                with torch.no_grad():
                    ot = torch.tensor(obs_n, device=dev)
                    a_t, lp_t, v_t = policy.act(ot, deterministic=False)
                a_np = a_t.cpu().numpy()
                next_obs, rews, dones, infos = vec.step(a_np)

                buf_obs[t] = obs_n
                buf_act[t] = a_np
                buf_lp[t] = lp_t.cpu().numpy()
                buf_rew[t] = rews
                buf_done[t] = dones.astype(np.float32)
                buf_val[t] = v_t.cpu().numpy()

                cur_ret += rews
                for ei, info in enumerate(infos):
                    if info is not None:
                        ep_returns.append(float(cur_ret[ei]))
                        ep_success.append(1.0 if info['success'] else 0.0)
                        ep_unlock.append(1.0 if info['unlocked_ever'] else 0.0)
                        ep_lids.append(float(info['lid_deg']))
                        cur_ret[ei] = 0.0
                obs_cur = next_obs

            with torch.no_grad():
                last_v = policy.critic(torch.tensor(norm_obs_np(obs_cur), device=dev)).squeeze(-1).cpu().numpy()

            # GAE
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done[t]
                next_v = last_v if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_v * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lam * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            b_obs = torch.tensor(buf_obs.reshape(-1, obs_dim), device=dev)
            b_act = torch.tensor(buf_act.reshape(-1, act_dim), device=dev)
            b_lp = torch.tensor(buf_lp.reshape(-1), device=dev)
            b_adv = torch.tensor(adv.reshape(-1), device=dev)
            b_ret = torch.tensor(ret.reshape(-1), device=dev)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            # Decaying DAPG behavioral-cloning regularizer
            lambda_bc = 0.40 * (0.95 ** (it - 1))
            total_n = len(b_obs)
            last_bc_loss = 0.0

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
                    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt.step()

            sr = float(np.mean(ep_success)) if ep_success else 0.0
            ur = float(np.mean(ep_unlock)) if ep_unlock else 0.0
            mr = float(np.mean(ep_returns)) if ep_returns else 0.0
            ml = float(np.mean(ep_lids)) if ep_lids else 0.0
            wall = time.perf_counter() - t_it

            row = {
                'iter': it,
                'episodes': len(ep_success),
                'success_rate': round(sr, 4),
                'unlock_rate': round(ur, 4),
                'mean_ep_return': round(mr, 2),
                'mean_end_lid_deg': round(ml, 2),
                'bc_loss': round(last_bc_loss, 5),
                'lambda_bc': round(lambda_bc, 4),
                'std_mean': round(float(torch.exp(policy.log_std).mean().item()), 4),
                'wall_s': round(wall, 1),
            }
            history.append(row)
            with log_path.open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(f'[PPO {it:2d}/{args.iters}] eps={len(ep_success):2d} SR={sr*100:5.1f}% UNLOCK={ur*100:5.1f}% ret={mr:6.1f} lid={ml:5.1f}deg bc={last_bc_loss:.5f} wall={wall:.1f}s', flush=True)

            if sr >= best_sr:
                best_sr = sr
                torch.save({
                    'model': policy.state_dict(),
                    'obs_mean': obs_mean,
                    'obs_std': obs_std,
                    'use_tactile': use_tactile,
                    'iter': it,
                    'success_rate': sr,
                }, run_dir / 'best_policy.pt')

            if it % 5 == 0 or it == args.iters:
                plot_curves(history, run_dir / 'training_curves.png', args.tag)

        torch.save({
            'model': policy.state_dict(),
            'obs_mean': obs_mean,
            'obs_std': obs_std,
            'use_tactile': use_tactile,
            'iter': args.iters,
        }, run_dir / 'final_policy.pt')
    finally:
        vec.close()


if __name__ == '__main__':
    main()

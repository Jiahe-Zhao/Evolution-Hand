"""All-GPU Batched RSL-RL PPO Trainer for Mineral v3 Multi-Scene Suite (5 concurrent scenes on RTX 4090)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import argparse
import json
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from env_humanlike_gpu import MineralV3Multi5GPUEnv, SCENE_CONFIGS


class RunningObsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_cnt = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + delta.pow(2) * (self.count * b_cnt / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-4))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-5), -10.0, 10.0)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, init_std: float = 0.6):
        super().__init__()
        self.obs_norm = RunningObsNorm(obs_dim)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def act(self, obs: torch.Tensor):
        x = self.obs_norm(obs)
        mu = self.actor(x)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mu)
        dist = Normal(mu, std)
        raw_a = dist.sample()
        lp = dist.log_prob(raw_a).sum(dim=-1)
        v = self.critic(x).squeeze(-1)
        return raw_a, lp, v, mu, std

    def evaluate(self, obs: torch.Tensor, raw_a: torch.Tensor):
        x = self.obs_norm(obs)
        mu = self.actor(x)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mu)
        dist = Normal(mu, std)
        lp = dist.log_prob(raw_a).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        v = self.critic(x).squeeze(-1)
        return lp, ent, v, mu, std

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.obs_norm(obs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, choices=list(SCENE_CONFIGS.keys()))
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--steps-per-env", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pen-coef", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    args = p.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"{_DATA}/mineral_v3_rl_multi5/runs_p0_v3/{args.scene}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    torch.manual_seed(args.seed)
    env = MineralV3Multi5GPUEnv(args.scene, num_envs=args.num_envs, seed=args.seed, pen_coef=args.pen_coef)
    ac = ActorCritic(env.obs_dim, env.act_dim, init_std=0.5).to(device)
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["model"])
        print(f"[RESUME] Loaded {args.resume}", flush=True)
    lr = float(args.lr)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)

    N, T = args.num_envs, args.steps_per_env
    gamma, lam = 0.99, 0.95
    clip_eps, ent_coef, desired_kl = 0.2, 0.005, 0.01

    obs_buf = torch.zeros((T, N, env.obs_dim), device=device)
    act_buf = torch.zeros((T, N, env.act_dim), device=device)
    lp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    mu_buf = torch.zeros((T, N, env.act_dim), device=device)
    std_buf = torch.zeros((T, N, env.act_dim), device=device)

    obs = env.reset_all()
    ep_sr_q, ep_pass_q, ep_pen_q, ep_self_q, ep_met_q, ep_len_q = (deque(maxlen=512) for _ in range(6))
    best_key = (-1.0, -1.0, -1e9)
    history = []
    t_start = time.perf_counter()

    print(f"[START {args.scene}] {SCENE_CONFIGS[args.scene]['title']} | N={N} T={T} iters={args.iters} obs={env.obs_dim} act={env.act_dim}", flush=True)

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        ac.eval()
        with torch.no_grad():
            for t in range(T):
                ac.obs_norm.update(obs)
                raw_a, lp, v, mu, std = ac.act(obs)
                obs_buf[t] = obs
                act_buf[t] = raw_a
                lp_buf[t] = lp
                val_buf[t] = v
                mu_buf[t] = mu
                std_buf[t] = std

                next_obs, rew, term, trunc, ex = env.step(raw_a)
                # Proper truncation bootstrap
                if trunc.any():
                    v_boot = ac.critic(ac.obs_norm(next_obs)).squeeze(-1)
                    rew = rew + gamma * v_boot * trunc.float()

                rew_buf[t] = rew
                done_buf[t] = (term | trunc).float()
                obs = next_obs

                if ex:
                    ep_sr_q.extend(ex["ep_success"].cpu().tolist())
                    ep_pass_q.extend(ex["ep_phys_pass"].cpu().tolist())
                    ep_pen_q.extend(ex["ep_max_pen_mm"].cpu().tolist())
                    ep_self_q.extend(ex["ep_max_self_n"].cpu().tolist())
                    ep_met_q.extend(ex["ep_metric"].cpu().tolist())
                    ep_len_q.extend(ex["ep_len"].cpu().tolist())

            last_v = ac.critic(ac.obs_norm(obs)).squeeze(-1)
            adv = torch.zeros((T, N), device=device)
            gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nxt_v = last_v if t == T - 1 else val_buf[t + 1]
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma * nxt_v * mask - val_buf[t]
                gae = delta + gamma * lam * mask * gae
                adv[t] = gae
            ret = adv + val_buf

        # PPO update (4 epochs, 4 minibatches)
        ac.train()
        f_obs = obs_buf.reshape(-1, env.obs_dim)
        f_act = act_buf.reshape(-1, env.act_dim)
        f_lp = lp_buf.reshape(-1)
        f_adv = adv.reshape(-1)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.reshape(-1)
        f_mu = mu_buf.reshape(-1, env.act_dim)
        f_std = std_buf.reshape(-1, env.act_dim)

        B = f_obs.shape[0]
        mb = B // 4
        kls = []
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for s in range(0, B, mb):
                bi = perm[s : s + mb]
                new_lp, ent, new_v, new_mu, new_std = ac.evaluate(f_obs[bi], f_act[bi])
                with torch.no_grad():
                    kl = (
                        torch.log(new_std / (f_std[bi] + 1e-8))
                        + (f_std[bi].pow(2) + (f_mu[bi] - new_mu).pow(2)) / (2.0 * new_std.pow(2) + 1e-8)
                        - 0.5
                    ).sum(dim=-1).mean()
                    kls.append(float(kl.item()))
                ratio = torch.exp(torch.clamp(new_lp - f_lp[bi], -5.0, 5.0))
                s1 = ratio * f_adv[bi]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * f_adv[bi]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * (new_v - f_ret[bi]).pow(2).mean()
                loss = p_loss + 0.5 * v_loss - ent_coef * ent.mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        mean_kl = float(np.mean(kls))
        if mean_kl > desired_kl * 2.0:
            lr = max(1e-5, lr / 1.5)
        elif mean_kl < desired_kl / 2.0:
            lr = min(3e-4, lr * 1.3)
        for pg in opt.param_groups:
            pg["lr"] = lr

        dt = time.perf_counter() - t0
        sps = (N * T) / max(dt, 1e-6)

        if it == 1 or it % 50 == 0 or it == args.iters:
            sr = float(np.mean(ep_sr_q) * 100.0) if ep_sr_q else 0.0
            ps = float(np.mean(ep_pass_q) * 100.0) if ep_pass_q else 0.0
            pm = float(np.mean(ep_pen_q)) if ep_pen_q else 0.0
            sm = float(np.mean(ep_self_q)) if ep_self_q else 0.0
            mt = float(np.mean(ep_met_q)) if ep_met_q else 0.0
            ln = float(np.mean(ep_len_q)) if ep_len_q else 0.0
            rec = dict(iter=it, steps=it*N*T, sps=round(sps, 0), sr_pct=round(sr, 1), pass_pct=round(ps, 1),
                       pen_mm=round(pm, 2), self_n=round(sm, 2), metric=round(mt, 1), ep_len=round(ln, 1),
                       kl=round(mean_kl, 4), lr=lr, wall_s=round(time.perf_counter() - t_start, 1))
            history.append(rec)
            print(
                f"[{args.scene:8s} it {it:4d}/{args.iters}] {sps:6.0f} sps | SR={sr:5.1f}% PASS={ps:5.1f}% | pen={pm:4.2f}mm self={sm:4.2f}N met={mt:5.1f} len={ln:5.1f} | kl={mean_kl:.4f} lr={lr:.1e}",
                flush=True,
            )
            key = (ps, sr, -pm)
            if key > best_key and it >= 100:
                best_key = key
                torch.save({"model": ac.state_dict(), "scene": args.scene, "iter": it, "rec": rec}, out_dir / "ckpt_best.pt")
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    torch.save({"model": ac.state_dict(), "scene": args.scene, "iter": args.iters}, out_dir / "ckpt_final.pt")
    print(f"[DONE {args.scene}] Total wall={time.perf_counter()-t_start:.1f}s | best_key={best_key}", flush=True)


if __name__ == "__main__":
    main()

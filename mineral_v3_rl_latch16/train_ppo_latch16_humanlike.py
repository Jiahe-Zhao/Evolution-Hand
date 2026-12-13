"""All-GPU RSL-RL style PPO trainer v2 for Mineral v3 Scene 16.

Supports Implicit PD, GPU tactile (32D), anti-farming reward, and per-substep
penetration / self-contact physical acceptance tracking.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import argparse
import json
import resource
import time

import torch
import torch.nn as nn
from torch.distributions import Normal

from env_latch16_humanlike import MineralV3Latch16GPUEnvV2


class RunningMeanStdGPU:
    def __init__(self, shape, device, eps=1e-4):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = torch.tensor(eps, dtype=torch.float32, device=device)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m2 = self.var * self.count + batch_var * batch_count + delta * delta * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: torch.Tensor):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -10.0, 10.0)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(256, 256, 128), init_std=0.6):
        super().__init__()
        self.actor = self._mlp(obs_dim, act_dim, hidden)
        self.critic = self._mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.log(torch.tensor(init_std)))))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.41421356)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    @staticmethod
    def _mlp(in_d, out_d, hidden):
        layers = []
        d = in_d
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, out_d))
        return nn.Sequential(*layers)

    def forward(self, obs):
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 1.0))
        val = self.critic(obs).squeeze(-1)
        return mean, std, val

    def act(self, obs):
        mean, std, val = self.forward(obs)
        dist = Normal(mean, std)
        raw_act = dist.sample()
        logp = dist.log_prob(raw_act).sum(dim=-1)
        return raw_act, logp, val, mean, std

    def evaluate(self, obs, raw_act):
        mean, std, val = self.forward(obs)
        dist = Normal(mean, std)
        logp = dist.log_prob(raw_act).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, val, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--side", type=str, default="left")
    ap.add_argument("--sim-dt", type=float, default=0.001)
    ap.add_argument("--substeps", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--desired-kl", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--vf-coef", type=float, default=1.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--no-tactile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=f"{_DATA}/mineral_v3_rl_latch16/runs/left_n2048_v2_implicit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")

    t_init0 = time.perf_counter()
    env = MineralV3Latch16GPUEnvV2(
        num_envs=args.num_envs,
        side=args.side,
        device="cuda:0",
        sim_dt=args.sim_dt,
        substeps=args.substeps,
        use_tactile=not args.no_tactile,
        seed=args.seed,
    )
    t_init = time.perf_counter() - t_init0

    N = env.num_envs
    T = args.horizon
    obs_dim = env.obs_dim
    act_dim = env.act_dim

    obs_rms = RunningMeanStdGPU((obs_dim,), device)
    ac = ActorCritic(obs_dim, act_dim).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)

    buf_obs = torch.zeros((T, N, obs_dim), dtype=torch.float32, device=device)
    buf_act = torch.zeros((T, N, act_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_mu = torch.zeros((T, N, act_dim), dtype=torch.float32, device=device)
    buf_std = torch.zeros((T, N, act_dim), dtype=torch.float32, device=device)

    obs = env.reset_all()
    obs_rms.update(obs)

    with torch.no_grad():
        nobs_chk = obs_rms.normalize(obs)
        ra_chk, lp_old, _, _, _ = ac.act(nobs_chk)
        lp_new, _, _, _, _ = ac.evaluate(nobs_chk, ra_chk)
        max_ratio_err = float((torch.exp(lp_new - lp_old) - 1.0).abs().max().item())
        assert max_ratio_err < 1e-5, f"Ratio sanity check failed: {max_ratio_err}"

    free_b, total_b = torch.cuda.mem_get_info()
    init_vram = (total_b - free_b) / (1024**3)
    print(
        f"[INIT v2] N={N} dt={args.sim_dt} sub={args.substeps} obs={obs_dim} (tactile={not args.no_tactile}) "
        f"act={act_dim} init={t_init:.1f}s VRAM={init_vram:.2f}/{total_b/(1024**3):.1f}GiB ratio_err={max_ratio_err:.2e}",
        flush=True,
    )

    start_iter = 0
    total_steps = 0
    lr = args.lr
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        ac.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        obs_rms.mean = ck["obs_rms"]["mean"].to(device)
        obs_rms.var = ck["obs_rms"]["var"].to(device)
        obs_rms.count = ck["obs_rms"]["count"].to(device)
        start_iter = int(ck.get("iter", 0))
        total_steps = int(ck.get("total_steps", 0))
        lr = float(opt.param_groups[0]["lr"])
        print(f"[RESUME] from {args.resume} at iter={start_iter} steps={total_steps/1e6:.2f}M lr={lr:.1e}", flush=True)
    t_start = time.perf_counter()

    for it in range(start_iter + 1, start_iter + args.iters + 1):
        t_roll0 = time.perf_counter()
        ep_rets, ep_succs, ep_phys, ep_unlocks, ep_bolts, ep_lids, ep_pens, ep_selfs, ep_nonfin = (
            [], [], [], [], [], [], [], [], []
        )

        with torch.no_grad():
            for t in range(T):
                obs_rms.update(obs)
                nobs = obs_rms.normalize(obs)
                raw_act, logp, val, mu, std = ac.act(nobs)
                next_obs, rew, terminated, truncated, extras = env.step(raw_act)

                if truncated.any():
                    term_nobs = obs_rms.normalize(extras["terminal_obs"])
                    _, _, term_val = ac.forward(term_nobs)
                    rew = rew + args.gamma * truncated.float() * term_val

                buf_obs[t] = nobs
                buf_act[t] = raw_act
                buf_logp[t] = logp
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = (terminated | truncated).float()
                buf_mu[t] = mu
                buf_std[t] = std

                if "done_count" in extras:
                    ep_rets.append(extras["ep_ret"])
                    ep_succs.append(extras["ep_success"])
                    ep_phys.append(extras["ep_phys_pass"])
                    ep_unlocks.append(extras["ep_unlocked"])
                    ep_bolts.append(extras["ep_max_bolt"])
                    ep_lids.append(extras["ep_max_lid"])
                    ep_pens.append(extras["ep_max_pen_mm"])
                    ep_selfs.append(extras["ep_max_self_n"])
                    ep_nonfin.append(extras["ep_nonfinite"])

                obs = next_obs

            _, _, last_val = ac.forward(obs_rms.normalize(obs))
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                non_term = 1.0 - buf_done[t]
                next_v = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * next_v * non_term - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        torch.cuda.synchronize()
        t_roll = time.perf_counter() - t_roll0

        t_upd0 = time.perf_counter()
        B = T * N
        f_obs = buf_obs.reshape(B, obs_dim)
        f_act = buf_act.reshape(B, act_dim)
        f_logp = buf_logp.reshape(B)
        f_adv = adv.reshape(B)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.reshape(B)
        f_mu_old = buf_mu.reshape(B, act_dim)
        f_std_old = buf_std.reshape(B, act_dim)

        mb_size = B // args.num_minibatches
        mean_kl = 0.0
        mean_vloss = 0.0
        n_mb = 0

        for _ in range(args.epochs):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                new_logp, ent, new_val, mu_new, std_new = ac.evaluate(f_obs[idx], f_act[idx])

                with torch.no_grad():
                    kl = torch.sum(
                        torch.log(std_new / (f_std_old[idx] + 1e-8))
                        + (f_std_old[idx].pow(2) + (f_mu_old[idx] - mu_new).pow(2)) / (2.0 * std_new.pow(2) + 1e-8)
                        - 0.5,
                        dim=-1,
                    ).mean().item()
                    if args.desired_kl > 0:
                        if kl > args.desired_kl * 2.0:
                            lr = max(1e-5, lr / 1.5)
                        elif kl < args.desired_kl * 0.5 and kl > 0.0:
                            lr = min(1e-2, lr * 1.5)
                        for pg in opt.param_groups:
                            pg["lr"] = lr

                ratio = torch.exp(new_logp - f_logp[idx])
                surr1 = ratio * f_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * f_adv[idx]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * (new_val - f_ret[idx]).pow(2).mean()
                loss = pi_loss + args.vf_coef * v_loss - args.ent_coef * ent.mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), args.max_grad_norm)
                opt.step()

                mean_kl += kl
                mean_vloss += float(v_loss.item())
                n_mb += 1

        torch.cuda.synchronize()
        t_upd = time.perf_counter() - t_upd0
        t_iter = t_roll + t_upd
        total_steps += B

        roll_tps = B / t_roll
        tot_tps = B / t_iter
        free_b, total_b = torch.cuda.mem_get_info()
        vram_gb = (total_b - free_b) / (1024**3)
        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)

        n_done = sum(int(x.numel()) for x in ep_rets)
        mean_ret = float(torch.cat(ep_rets).mean().item()) if n_done else float(env.ep_ret.mean().item())
        sr = float(torch.cat(ep_succs).mean().item()) if n_done else 0.0
        phys_pass = float(torch.cat(ep_phys).mean().item()) if n_done else 0.0
        unlock = float(torch.cat(ep_unlocks).mean().item()) if n_done else float(env.unlocked_ever.float().mean().item())
        max_bolt = float(torch.cat(ep_bolts).mean().item()) if n_done else float(env.ep_max_bolt.mean().item())
        max_lid = float(torch.cat(ep_lids).mean().item()) if n_done else float(env.ep_max_lid.mean().item())
        max_pen = float(torch.cat(ep_pens).mean().item()) if n_done else float(env.ep_max_pen_mm.mean().item())
        max_self = float(torch.cat(ep_selfs).mean().item()) if n_done else float(env.ep_max_self_n.mean().item())
        nonfin = float(torch.cat(ep_nonfin).mean().item()) if n_done else 0.0
        tac_mean = float(env.tactile_load_t.mean().item() / env.substeps)
        kl_val = mean_kl / max(n_mb, 1)

        rec = dict(
            iter=it,
            total_steps=total_steps,
            elapsed_s=round(time.perf_counter() - t_start, 2),
            roll_tps=round(roll_tps, 1),
            tot_tps=round(tot_tps, 1),
            t_roll_s=round(t_roll, 3),
            t_upd_s=round(t_upd, 3),
            vram_gb=round(vram_gb, 2),
            rss_gb=round(rss_gb, 2),
            n_done=n_done,
            ep_ret=round(mean_ret, 2),
            sr=round(sr, 4),
            phys_pass=round(phys_pass, 4),
            unlock=round(unlock, 4),
            max_bolt_mm=round(max_bolt, 2),
            max_lid_deg=round(max_lid, 2),
            max_pen_mm=round(max_pen, 3),
            max_self_n=round(max_self, 3),
            tac_mean_n=round(tac_mean, 3),
            nonfin=round(nonfin, 4),
            kl=round(kl_val, 5),
            lr=round(lr, 6),
        )
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        if it <= start_iter + 5 or it % 10 == 0 or it == start_iter + args.iters:
            print(
                f"Iter {it:3d}/{start_iter + args.iters} | {total_steps/1e6:5.2f}M | "
                f"tps={tot_tps:6.0f} (upd {t_upd:.2f}s) | VRAM={vram_gb:4.2f}G | "
                f"done={n_done:4d} ret={mean_ret:6.1f} unl={unlock*100:4.1f}% "
                f"SR={sr*100:4.1f}% PASS={phys_pass*100:4.1f}% | "
                f"pen={max_pen:.2f}mm self={max_self:.2f}N tac={tac_mean:.2f}N | "
                f"kl={kl_val:.4f} lr={lr:.1e}",
                flush=True,
            )

        if it % 50 == 0 or it == start_iter + args.iters:
            torch.save(
                {
                    "iter": it,
                    "total_steps": total_steps,
                    "model": ac.state_dict(),
                    "optimizer": opt.state_dict(),
                    "obs_rms": obs_rms.state_dict(),
                    "args": vars(args),
                },
                out_dir / f"ckpt_iter{it:04d}.pt",
            )


if __name__ == "__main__":
    main()

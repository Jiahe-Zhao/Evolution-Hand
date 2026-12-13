"""End-to-end SmolVLM2-500M Chunk-Relative VLA: SFT Cold-Start + Online Chunk-GRPO RFT in simulation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ["MUJOCO_GL"] = "egl"

import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_rft")

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from fast_render import FastLatchEGLRenderer
from smolvla_model import SmolVLAChunkPolicy


def norm_obs(obs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    x = torch.clamp((obs - mean) / std, -10.0, 10.0)
    x = x.clone()
    x[:, 93:121] = 0.0  # mask out time_left (93) and cur_target_can (94:121) to prevent clock/target shortcut!
    return x


def get_qcan_indep(env) -> torch.Tensor:
    return (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]


@torch.no_grad()
def evaluate_vla(policy, env, renderer, obs_mean, obs_std, chunk_scale, seed=999, deterministic=True):
    policy.eval()
    torch.manual_seed(seed)
    N = env.num_envs
    H = policy.chunk_size
    obs = env.reset_all()
    finished = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    res_sr = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    res_pass = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    res_unl = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    res_pen = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    res_self = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    res_lid = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    res_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")

    max_chunks = (env.max_steps + H - 1) // H
    step = 0
    for _ in range(max_chunks):
        rgb = renderer.render_batch_torch(env.q_view, torch.device("cuda:0"))
        nobs = norm_obs(obs, obs_mean, obs_std)
        q_anchor = get_qcan_indep(env).clone()
        chunk, _, _, _ = policy.sample_chunk(rgb, nobs, deterministic=deterministic)
        for k in range(H):
            if step >= env.max_steps:
                break
            desired = q_anchor + chunk[:, k, :] * chunk_scale
            act_k = torch.clamp((desired - get_qcan_indep(env)) / env.act_scale, -1.0, 1.0)
            prev_fin = finished.clone()
            obs, _, term, trunc, ex = env.step(act_k)
            step += 1
            just_done = (term | trunc) & (~prev_fin)
            if just_done.any():
                done_ids = torch.nonzero(term | trunc, as_tuple=False).squeeze(-1)
                for ki, eid in enumerate(done_ids.tolist()):
                    if not prev_fin[eid]:
                        finished[eid] = True
                        res_sr[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                        res_pass[eid] = bool(ex["ep_phys_pass"][ki].item() > 0.5)
                        res_unl[eid] = bool(ex["ep_unlocked"][ki].item() > 0.5)
                        res_pen[eid] = ex["ep_max_pen_mm"][ki]
                        res_self[eid] = ex["ep_max_self_n"][ki]
                        res_lid[eid] = ex["ep_max_lid"][ki]
                        res_len[eid] = step
            if finished.all():
                break
        if finished.all():
            break

    return dict(
        n=N,
        unl_pct=round(float(res_unl.float().mean().item() * 100), 1),
        sr_pct=round(float(res_sr.float().mean().item() * 100), 1),
        pass_pct=round(float(res_pass.float().mean().item() * 100), 1),
        pen_mm=round(float(res_pen.mean().item()), 3),
        self_n=round(float(res_self.mean().item()), 3),
        lid_deg=round(float(res_lid.mean().item()), 1),
        len_steps=round(float(res_len.float().mean().item()), 1),
    )


def reset_grouped(env, n_groups: int, group_size: int):
    env.reset_all()
    for g in range(n_groups):
        base = g * group_size
        sl = slice(base, base + group_size)
        env.q_view[sl] = env.q_view[base : base + 1].expand(group_size, -1)
        env.qd_view[sl] = 0.0
        env.cur_target_can[sl] = env.cur_target_can[base : base + 1].expand(group_size, -1)
        env.target_view[sl] = env.target_view[base : base + 1].expand(group_size, -1)
    import newton
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    return env.get_obs()


def main():
    out_dir = Path(f"{_DATA}/mineral_v3_vla_rft/runs/smolvla_latch16_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ds = torch.load(f"{_DATA}/mineral_v3_vla_rft/demos_natural_vla.pt", map_location="cpu")
    ds_rgb = ds["rgb"]
    ds_obs = ds["obs"]
    ds_chunk = ds["chunk"]
    chunk_scale = ds["chunk_scale"].to(device)
    obs_mean = ds["obs_mean"].to(device)
    obs_std = ds["obs_std"].to(device)
    M = ds_rgb.shape[0]
    H = int(ds["chunk_size"])
    obs_dim = int(ds_obs.shape[1])
    act_dim = int(ds_chunk.shape[2])

    print(f"[DATA] Loaded M={M} chunk-relative natural samples (H={H}, obs={obs_dim}, act={act_dim})", flush=True)

    t0 = time.perf_counter()
    policy = SmolVLAChunkPolicy(obs_dim=obs_dim, act_dim=act_dim, chunk_size=H, unfreeze_last_k=2, init_std=0.035)
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in policy.parameters())
    print(f"[VLA] SmolVLM2-500M loaded in {time.perf_counter()-t0:.1f}s | trainable={trainable/1e6:.2f}M / total={total_p/1e6:.1f}M", flush=True)

    # Phase 1: SFT Cold-Start (800 steps ~ 4.7 epochs, ~95s on RTX 4090)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
    sft_steps = 800
    bs = 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sft_steps, eta_min=2e-5)

    t_sft = time.perf_counter()
    policy.train()
    for step in range(1, sft_steps + 1):
        idx = torch.randint(0, M, (bs,))
        rgb_b = ds_rgb[idx].to(device, non_blocking=True)
        obs_b = norm_obs(ds_obs[idx].to(device, non_blocking=True), obs_mean, obs_std)
        tgt_b = ds_chunk[idx].to(device, non_blocking=True)

        mean, _ = policy.forward(rgb_b, obs_b)
        loss = F.mse_loss(mean, tgt_b)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 100 == 0 or step == sft_steps:
            free_b, tot_b = torch.cuda.mem_get_info()
            vram = (tot_b - free_b) / (1024**3)
            print(f"[SFT] step {step:3d}/{sft_steps} | mse={loss.item():.6f} | lr={sched.get_last_lr()[0]:.1e} | VRAM={vram:.2f}G | t={time.perf_counter()-t_sft:.1f}s", flush=True)

    torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale}, out_dir / "vla_sft.pt")

    N = 32
    n_groups, group_size = 4, 8
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=260,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999,
    )
    renderer = FastLatchEGLRenderer(env.solver.mj_model, width=224, height=224)

    sft_eval = evaluate_vla(policy, env, renderer, obs_mean, obs_std, chunk_scale, seed=999, deterministic=True)
    print(f"[EVAL SFT] {sft_eval}", flush=True)

    # Phase 2: Online Chunk-GRPO RFT with KL anchor to SFT policy
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    opt_rft = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=3e-5, weight_decay=1e-4)
    rft_rounds = 20
    clip_eps = 0.2
    kl_coef = 0.05
    sft_anchor_coef = 0.15

    history = [{"phase": "sft_eval", **sft_eval}]
    for rnd in range(1, rft_rounds + 1):
        t_r0 = time.perf_counter()
        policy.eval()
        obs = reset_grouped(env, n_groups, group_size)

        finished = torch.zeros(N, dtype=torch.bool, device=device)
        ep_sr = torch.zeros(N, dtype=torch.float32, device=device)
        ep_pass = torch.zeros(N, dtype=torch.float32, device=device)
        ep_unl = torch.zeros(N, dtype=torch.float32, device=device)
        ep_pen = torch.zeros(N, dtype=torch.float32, device=device)
        ep_self = torch.zeros(N, dtype=torch.float32, device=device)
        ep_lid = torch.zeros(N, dtype=torch.float32, device=device)

        traj_rgb, traj_obs, traj_act, traj_logp, traj_alive = [], [], [], [], []
        max_chunks = (env.max_steps + H - 1) // H
        step = 0

        with torch.no_grad():
            for _ in range(max_chunks):
                alive = ~finished
                rgb = renderer.render_batch_torch(env.q_view, device)
                nobs = norm_obs(obs, obs_mean, obs_std)
                q_anchor = get_qcan_indep(env).clone()
                raw_chunk, logp, _, _ = policy.sample_chunk(rgb, nobs, deterministic=False)

                traj_rgb.append(rgb.cpu())
                traj_obs.append(nobs)
                traj_act.append(raw_chunk)
                traj_logp.append(logp)
                traj_alive.append(alive.float())

                for k in range(H):
                    if step >= env.max_steps:
                        break
                    desired = q_anchor + raw_chunk[:, k, :] * chunk_scale
                    act_k = torch.clamp((desired - get_qcan_indep(env)) / env.act_scale, -1.0, 1.0)
                    prev_fin = finished.clone()
                    obs, _, term, trunc, ex = env.step(act_k)
                    step += 1
                    just_done = (term | trunc) & (~prev_fin)
                    if just_done.any():
                        done_ids = torch.nonzero(term | trunc, as_tuple=False).squeeze(-1)
                        for ki, eid in enumerate(done_ids.tolist()):
                            if not prev_fin[eid]:
                                finished[eid] = True
                                ep_sr[eid] = ex["ep_success"][ki]
                                ep_pass[eid] = ex["ep_phys_pass"][ki]
                                ep_unl[eid] = ex["ep_unlocked"][ki]
                                ep_pen[eid] = ex["ep_max_pen_mm"][ki]
                                ep_self[eid] = ex["ep_max_self_n"][ki]
                                ep_lid[eid] = ex["ep_max_lid"][ki]
                    if finished.all():
                        break
                if finished.all():
                    break

        scores = (
            3.0 * ep_pass
            + 1.5 * ep_sr
            + 0.3 * ep_unl
            + 0.005 * torch.clamp(ep_lid, 0.0, 80.0)
            - 1.0 * torch.clamp(ep_pen - 0.8, min=0.0, max=3.0)
            - 0.5 * torch.clamp(ep_self - 1.0, min=0.0, max=3.0)
        )
        scores_g = scores.view(n_groups, group_size)
        adv_g = (scores_g - scores_g.mean(dim=1, keepdim=True)) / (scores_g.std(dim=1, keepdim=True) + 1e-5)
        adv = adv_g.reshape(N)

        C = len(traj_rgb)
        flat_rgb = torch.cat(traj_rgb, dim=0)
        flat_obs = torch.cat(traj_obs, dim=0)
        flat_act = torch.cat(traj_act, dim=0)
        flat_old_lp = torch.cat(traj_logp, dim=0)
        flat_alive = torch.cat(traj_alive, dim=0) > 0.5
        flat_adv = adv.unsqueeze(0).expand(C, -1).reshape(-1)

        valid_idx = torch.nonzero(flat_alive, as_tuple=False).squeeze(-1)
        policy.train()
        kl_vals = []
        perm = valid_idx[torch.randperm(valid_idx.numel(), device=device)]
        mb = 32
        for start in range(0, min(perm.numel(), 256), mb):
            bi = perm[start : start + mb]
            rgb_b = flat_rgb[bi.cpu()].to(device, non_blocking=True)
            obs_b = flat_obs[bi]
            act_b = flat_act[bi]
            old_lp_b = flat_old_lp[bi]
            adv_b = flat_adv[bi]

            new_lp, ent, mu_new, std_new = policy.eval_chunk(rgb_b, obs_b, act_b)
            with torch.no_grad():
                _, _, mu_ref, std_ref = ref_policy.eval_chunk(rgb_b, obs_b, act_b)
            kl_ref = (
                torch.log(std_ref / (std_new + 1e-8))
                + (std_new.pow(2) + (mu_new - mu_ref).pow(2)) / (2.0 * std_ref.pow(2) + 1e-8)
                - 0.5
            ).mean()

            ratio = torch.exp(torch.clamp(new_lp - old_lp_b, -5.0, 5.0))
            s1 = ratio * adv_b
            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
            grpo_loss = -torch.min(s1, s2).mean()

            s_idx = torch.randint(0, M, (16,))
            s_mu, _ = policy.forward(
                ds_rgb[s_idx].to(device, non_blocking=True),
                norm_obs(ds_obs[s_idx].to(device, non_blocking=True), obs_mean, obs_std),
            )
            sft_anc = F.mse_loss(s_mu, ds_chunk[s_idx].to(device, non_blocking=True))

            loss = grpo_loss + kl_coef * kl_ref + sft_anchor_coef * sft_anc
            opt_rft.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_rft.step()
            kl_vals.append(float(kl_ref.item()))

        free_b, tot_b = torch.cuda.mem_get_info()
        vram = (tot_b - free_b) / (1024**3)
        rec = dict(
            phase="rft", round=rnd, dt_s=round(time.perf_counter() - t_r0, 1),
            score=round(float(scores.mean().item()), 3),
            unl_pct=round(float(ep_unl.mean().item() * 100), 1),
            sr_pct=round(float(ep_sr.mean().item() * 100), 1),
            pass_pct=round(float(ep_pass.mean().item() * 100), 1),
            pen_mm=round(float(ep_pen.mean().item()), 3),
            self_n=round(float(ep_self.mean().item()), 3),
            kl_ref=round(float(np.mean(kl_vals)), 4),
            vram_gb=round(vram, 2),
        )
        history.append(rec)
        print(
            "[RFT %2d/%d] %4.1fs | score=%5.2f unl=%5.1f%% SR=%5.1f%% PASS=%5.1f%% | pen=%.2fmm self=%.2fN | kl=%.4f VRAM=%.2fG"
            % (rnd, rft_rounds, rec["dt_s"], rec["score"], rec["unl_pct"], rec["sr_pct"], rec["pass_pct"], rec["pen_mm"], rec["self_n"], rec["kl_ref"], vram),
            flush=True,
        )

    rft_eval = evaluate_vla(policy, env, renderer, obs_mean, obs_std, chunk_scale, seed=999, deterministic=True)
    print(f"[EVAL POST-RFT] {rft_eval}", flush=True)
    history.append({"phase": "rft_eval", **rft_eval})

    torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale}, out_dir / "vla_rft.pt")
    (out_dir / "vla_rft_log.json").write_text(json.dumps(history, indent=2))
    renderer.close()


if __name__ == "__main__":
    main()

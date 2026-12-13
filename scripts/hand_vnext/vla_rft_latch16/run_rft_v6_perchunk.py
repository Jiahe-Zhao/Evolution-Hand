"""Per-Chunk Credit Assignment Online GRPO RFT with Frozen VLM Backbone.
- Freezes VLM (vision_model, connector, text_model) to preserve 96.9% SR visual grounding & prevent KL collapse.
- Fine-tunes only vlm_proj + obs_enc + action_head + log_std (~2M params).
- Assigns penetration penalty strictly to the exact chunk(s) where step_max_pen > 0.60mm,
  while preserving +SR/+PASS terminal credit across the episode.
"""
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
from collect_natural_demos_v6 import strip_obs_v6 as strip_obs, HIST_K, HIST_STRIDE, OBS_C_DIM
from train_vla_v6 import HistoryBufferGPU, norm_obs, get_qcan_indep, evaluate_vla, reset_grouped


def main():
    sft_dir = Path(f"{_DATA}/mineral_v3_vla_rft/runs/smolvla_latch16_v6_clean_obs")
    out_dir = Path(f"{_DATA}/mineral_v3_vla_rft/runs/smolvla_latch16_v6_perchunk_rft")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ds = torch.load(f"{_DATA}/mineral_v3_vla_rft/demos_natural_vla_v6.pt", map_location="cpu")
    ds_rgb, ds_obs, ds_chunk = ds["rgb"], ds["obs"], ds["chunk"]
    M = ds_rgb.shape[0]

    ckpt = torch.load(sft_dir / "vla_sft.pt", map_location=device, weights_only=False)
    obs_mean = ckpt["obs_mean"].to(device)
    obs_std = ckpt["obs_std"].to(device)
    chunk_scale = ckpt["chunk_scale"].to(device)

    policy = SmolVLAChunkPolicy(obs_dim=376, act_dim=27, chunk_size=8, unfreeze_last_k=2, init_std=0.006)
    policy.load_state_dict(ckpt["model"])
    with torch.no_grad():
        policy.log_std.fill_(float(np.log(0.006)))

    # Freeze VLM backbone completely; only adapt vlm_proj + obs_enc + action_head + log_std
    for p in policy.vlm.parameters():
        p.requires_grad = False
    policy.vlm.eval()
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[RFT-PERCHUNK] VLM frozen. Trainable head params: {n_train/1e6:.2f}M", flush=True)

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    N = 32
    n_groups, group_size = 4, 8
    exec_steps = 4
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=260,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999,
    )
    renderer = FastLatchEGLRenderer(env.solver.mj_model, width=224, height=224)

    sft_eval = evaluate_vla(policy, env, renderer, obs_mean, obs_std, chunk_scale, exec_steps=exec_steps, seed=999, deterministic=True)
    print(f"[SFT BASELINE] {sft_eval}", flush=True)

    opt_rft = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-4)
    rft_rounds = 40
    clip_eps = 0.2
    kl_coef = 0.03
    sft_anchor_coef = 0.05

    history = [{"phase": "sft_eval", **sft_eval}]
    hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
    best_eval_key = (sft_eval["pass_pct"], sft_eval["sr_pct"], -sft_eval["pen_mm"])

    # Pre-encode a small pool of SFT anchor vlm features (512 samples) for ultra-fast anchor loss
    with torch.no_grad():
        anc_idx = torch.randperm(M)[:512]
        anc_vfeat = []
        for s in range(0, 512, 32):
            anc_vfeat.append(policy.encode_vlm(ds_rgb[anc_idx[s:s+32]].to(device)))
        anc_vfeat = torch.cat(anc_vfeat, dim=0)
        anc_obs = norm_obs(ds_obs[anc_idx].to(device), obs_mean, obs_std)
        anc_chunk = ds_chunk[anc_idx].to(device)

    for rnd in range(1, rft_rounds + 1):
        t_r0 = time.perf_counter()
        policy.eval()
        obs = reset_grouped(env, n_groups, group_size)
        hb.reset(strip_obs(obs))

        finished = torch.zeros(N, dtype=torch.bool, device=device)
        ep_sr = torch.zeros(N, dtype=torch.float32, device=device)
        ep_pass = torch.zeros(N, dtype=torch.float32, device=device)
        ep_unl = torch.zeros(N, dtype=torch.float32, device=device)
        ep_pen = torch.zeros(N, dtype=torch.float32, device=device)
        ep_self = torch.zeros(N, dtype=torch.float32, device=device)
        ep_lid = torch.zeros(N, dtype=torch.float32, device=device)

        traj_vfeat, traj_obs, traj_act, traj_logp, traj_alive, traj_cpen, traj_cself = [], [], [], [], [], [], []
        step = 0

        with torch.no_grad():
            while step < env.max_steps and not finished.all():
                alive = ~finished
                rgb = renderer.render_batch_torch(env.q_view, device)
                vfeat = policy.encode_vlm(rgb)  # Cached frozen VLM feature!
                nobs = norm_obs(hb.get(), obs_mean, obs_std)
                q_anchor = get_qcan_indep(env).clone()

                h = torch.cat([policy.vlm_proj(vfeat), policy.obs_enc(nobs)], dim=-1)
                mean = policy.action_head(h).view(-1, policy.chunk_size, policy.act_dim)
                std = torch.exp(torch.clamp(policy.log_std, -6.5, -0.3)).view(1, policy.chunk_size, policy.act_dim).expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                raw_chunk = dist.sample()
                logp = dist.log_prob(raw_chunk).sum(dim=(-1, -2))

                c_pen = torch.zeros(N, dtype=torch.float32, device=device)
                c_self = torch.zeros(N, dtype=torch.float32, device=device)

                for k in range(exec_steps):
                    if step >= env.max_steps:
                        break
                    desired = q_anchor + raw_chunk[:, k, :] * chunk_scale
                    act_k = torch.clamp((desired - get_qcan_indep(env)) / env.act_scale, -1.0, 1.0)
                    prev_fin = finished.clone()
                    obs, _, term, trunc, ex = env.step(act_k)
                    c_pen = torch.maximum(c_pen, env.step_max_pen_t)
                    c_self = torch.maximum(c_self, env.step_max_self_t)
                    hb.push(strip_obs(obs))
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

                traj_vfeat.append(vfeat)
                traj_obs.append(nobs)
                traj_act.append(raw_chunk)
                traj_logp.append(logp)
                traj_alive.append(alive.float())
                traj_cpen.append(c_pen)
                traj_cself.append(c_self)

        # Per-chunk credit assignment:
        # Local penalty ONLY on chunks where pen > 0.60mm or self > 0.30N
        # + episode-level task success / strict pass credit
        C = len(traj_vfeat)
        cpen_t = torch.stack(traj_cpen, dim=0)     # (C, N)
        cself_t = torch.stack(traj_cself, dim=0)   # (C, N)
        # Also propagate 0.5x penalty to previous chunk (c-1) since entering contact causes pen in chunk c
        cpen_credit = cpen_t.clone()
        if C > 1:
            cpen_credit[:-1] = torch.maximum(cpen_credit[:-1], 0.7 * cpen_t[1:])

        r_local = (
            -3.0 * torch.clamp(cpen_credit - 0.60, min=0.0, max=2.0)
            - 0.6 * torch.clamp(cself_t - 0.30, min=0.0, max=2.0)
        )  # (C, N)
        r_term = (
            4.0 * ep_pass
            + 3.0 * ep_sr
            + 0.5 * ep_unl
            - 1.0 * torch.clamp(ep_pen - 0.70, min=0.0, max=2.0)
        )  # (N,)
        # Combine per-chunk score and group-normalize PER CHUNK STEP c
        chunk_scores = r_local + 0.5 * r_term.unsqueeze(0)  # (C, N)
        cs_g = chunk_scores.view(C, n_groups, group_size)
        adv_g = (cs_g - cs_g.mean(dim=2, keepdim=True)) / (cs_g.std(dim=2, keepdim=True) + 1e-4)
        flat_adv = adv_g.reshape(C * N)

        flat_vfeat = torch.cat(traj_vfeat, dim=0)
        flat_obs = torch.cat(traj_obs, dim=0)
        flat_act = torch.cat(traj_act, dim=0)
        flat_old_lp = torch.cat(traj_logp, dim=0)
        flat_alive = torch.cat(traj_alive, dim=0) > 0.5

        valid_idx = torch.nonzero(flat_alive, as_tuple=False).squeeze(-1)
        policy.train()
        policy.vlm.eval()
        kl_vals = []
        # Fast head-only updates (2 epochs over all valid chunks in ~0.2s!)
        for _ep in range(2):
            perm = valid_idx[torch.randperm(valid_idx.numel(), device=device)]
            mb = 64
            for start in range(0, perm.numel(), mb):
                bi = perm[start : start + mb]
                vf_b = flat_vfeat[bi]
                obs_b = flat_obs[bi]
                act_b = flat_act[bi]
                old_lp_b = flat_old_lp[bi]
                adv_b = flat_adv[bi]

                h_new = torch.cat([policy.vlm_proj(vf_b), policy.obs_enc(obs_b)], dim=-1)
                mu_new = policy.action_head(h_new).view(-1, policy.chunk_size, policy.act_dim)
                std_new = torch.exp(torch.clamp(policy.log_std, -6.5, -0.3)).view(1, policy.chunk_size, policy.act_dim).expand_as(mu_new)
                dist_new = torch.distributions.Normal(mu_new, std_new)
                new_lp = dist_new.log_prob(act_b).sum(dim=(-1, -2))

                with torch.no_grad():
                    h_ref = torch.cat([ref_policy.vlm_proj(vf_b), ref_policy.obs_enc(obs_b)], dim=-1)
                    mu_ref = ref_policy.action_head(h_ref).view(-1, ref_policy.chunk_size, ref_policy.act_dim)
                    std_ref = torch.exp(torch.clamp(ref_policy.log_std, -6.5, -0.3)).view(1, ref_policy.chunk_size, ref_policy.act_dim).expand_as(mu_ref)

                kl_ref = (
                    torch.log(std_ref / (std_new + 1e-8))
                    + (std_new.pow(2) + (mu_new - mu_ref).pow(2)) / (2.0 * std_ref.pow(2) + 1e-8)
                    - 0.5
                ).mean()

                ratio = torch.exp(torch.clamp(new_lp - old_lp_b, -5.0, 5.0))
                s1 = ratio * adv_b
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                grpo_loss = -torch.min(s1, s2).mean()

                ai = torch.randint(0, 512, (32,), device=device)
                h_anc = torch.cat([policy.vlm_proj(anc_vfeat[ai]), policy.obs_enc(anc_obs[ai])], dim=-1)
                mu_anc = policy.action_head(h_anc).view(-1, policy.chunk_size, policy.act_dim)
                sft_anc = F.mse_loss(mu_anc, anc_chunk[ai])

                loss = grpo_loss + kl_coef * kl_ref + sft_anchor_coef * sft_anc
                opt_rft.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt_rft.step()
                with torch.no_grad():
                    policy.log_std.clamp_(np.log(0.004), np.log(0.010))
                kl_vals.append(float(kl_ref.item()))

        rec = dict(
            phase="rft", round=rnd, dt_s=round(time.perf_counter() - t_r0, 1),
            score=round(float(r_term.mean().item()), 3),
            unl_pct=round(float(ep_unl.mean().item() * 100), 1),
            sr_pct=round(float(ep_sr.mean().item() * 100), 1),
            pass_pct=round(float(ep_pass.mean().item() * 100), 1),
            pen_mm=round(float(ep_pen.mean().item()), 3),
            self_n=round(float(ep_self.mean().item()), 3),
            kl_ref=round(float(np.mean(kl_vals)), 4),
            std=round(float(policy.log_std.exp().mean().item()), 4),
        )
        history.append(rec)
        print(
            "[PC-RFT %2d/%d] %4.1fs | score=%5.2f unl=%5.1f%% SR=%5.1f%% PASS=%5.1f%% | pen=%.2fmm self=%.2fN | kl=%.4f std=%.4f"
            % (rnd, rft_rounds, rec["dt_s"], rec["score"], rec["unl_pct"], rec["sr_pct"], rec["pass_pct"], rec["pen_mm"], rec["self_n"], rec["kl_ref"], rec["std"]),
            flush=True,
        )

        if rnd % 5 == 0 or rnd == rft_rounds:
            ev = evaluate_vla(policy, env, renderer, obs_mean, obs_std, chunk_scale, exec_steps=exec_steps, seed=999, deterministic=True)
            print(f"  --> [DET EVAL rnd {rnd:2d}] {ev}", flush=True)
            history.append({"phase": f"det_eval_{rnd}", **ev})
            ekey = (ev["pass_pct"], ev["sr_pct"], -ev["pen_mm"])
            if ekey > best_eval_key:
                best_eval_key = ekey
                torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale, "round": rnd, "eval": ev}, out_dir / "vla_rft_best.pt")
                print(f"  --> [NEW BEST SAVED] {ekey}", flush=True)

    torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale}, out_dir / "vla_rft_final.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    renderer.close()


if __name__ == "__main__":
    main()

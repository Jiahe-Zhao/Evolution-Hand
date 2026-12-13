"""Stage 2: Unified 4-Task Frozen-VLM Per-Chunk Online GRPO RFT (ZERO privileged object GT).
- Cycles across all 4 tasks (latch16, keys17, handle13, pebble07) with balanced 4-task SFT anchor.
- Freezes VLM backbone (only 0.84M action-head params trainable) to prevent KL collapse & cross-task forgetting.
- Per-chunk credit assignment targets penetration & self-contact strictly at offending contact chunks.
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
sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_multi5")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_4task")

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from env_multi5_gpu import MineralV3Multi5GPUEnv
from env_multi5_gpu_v4 import MineralV3Multi5GPUEnv as MineralV3Multi5GPUEnvV4
from fast_render_4task import MultiTaskEGLRenderer
from smolvla_multitask import MultiTaskSmolVLAPolicy
from collect_4task_demos import extract_privfree_obs, get_qcan_indep, HIST_K, HIST_STRIDE, OBS_C_DIM, TASK_NAMES
from train_4task_sft import HistoryBufferGPU, norm_obs
import newton


def reset_grouped(env, n_groups: int, group_size: int):
    env.reset_all()
    for g in range(n_groups):
        base = g * group_size
        sl = slice(base, base + group_size)
        env.q_view[sl] = env.q_view[base : base + 1].expand(group_size, -1)
        env.qd_view[sl] = 0.0
        env.cur_target_can[sl] = env.cur_target_can[base : base + 1].expand(group_size, -1)
        env.target_view[sl] = env.target_view[base : base + 1].expand(group_size, -1)
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)


@torch.no_grad()
def eval_env_fast(policy, env, renderer, task_id: int, obs_mean, obs_std, chunk_scale, exec_steps=4, seed=999):
    policy.eval()
    device = torch.device("cuda:0")
    scene_name = TASK_NAMES[task_id]
    N = env.num_envs
    torch.manual_seed(seed)
    env.reset_all()
    hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
    hb.reset(extract_privfree_obs(env))
    tid_t = torch.full((N,), task_id, dtype=torch.long, device=device)

    fin = torch.zeros(N, dtype=torch.bool, device=device)
    res_sr = torch.zeros(N, dtype=torch.bool, device=device)
    res_pass = torch.zeros(N, dtype=torch.bool, device=device)
    res_pen = torch.zeros(N, dtype=torch.float32, device=device)
    res_self = torch.zeros(N, dtype=torch.float32, device=device)
    max_lift = torch.zeros(N, dtype=torch.float32, device=device)

    max_s = 120 if scene_name == "pebble07" else env.max_steps
    step = 0
    while step < max_s and not fin.all():
        rgb = renderer.render_batch_torch(env.q_view, device)
        nobs = norm_obs(hb.get(), obs_mean, obs_std)
        q_anchor = get_qcan_indep(env).clone()
        chunk, _, _, _ = policy.sample_chunk(rgb, nobs, tid_t, deterministic=True)
        for k in range(exec_steps):
            if step >= max_s:
                break
            desired = q_anchor + chunk[:, k, :] * chunk_scale
            act_k = torch.clamp((desired - get_qcan_indep(env)) / env.act_scale, -1.0, 1.0)
            prev = fin.clone()
            _, _, term, trunc, ex = env.step(act_k)
            hb.push(extract_privfree_obs(env))
            if scene_name == "pebble07":
                cur_lift = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
                max_lift = torch.maximum(max_lift, cur_lift)
            step += 1
            if ex and ((term | trunc) & (~prev)).any():
                for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                    if not prev[eid]:
                        fin[eid] = True
                        res_sr[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                        res_pass[eid] = bool(ex["ep_phys_pass"][ki].item() > 0.5)
                        res_pen[eid] = ex["ep_max_pen_mm"][ki]
                        res_self[eid] = ex["ep_max_self_n"][ki]
            if fin.all():
                break

    res_pen = torch.where(fin, res_pen, env.ep_max_pen_mm)
    res_self = torch.where(fin, res_self, env.ep_max_self_n)
    if scene_name == "pebble07":
        res_sr = max_lift >= 12.0
        res_pass = res_sr & (res_pen < 0.80) & (res_self < 1.00)

    return dict(
        task=scene_name,
        sr_pct=round(float(res_sr.float().mean().item() * 100), 1),
        pass_pct=round(float(res_pass.float().mean().item() * 100), 1),
        pen_mm=round(float(res_pen.mean().item()), 3),
        self_n=round(float(res_self.mean().item()), 3),
    )


def main():
    sft_dir = Path(f"{_DATA}/mineral_v3_vla_4task/runs/sft_4task_privfree_v2")
    out_dir = Path(f"{_DATA}/mineral_v3_vla_4task/runs/rft_4task_perchunk")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ds = torch.load(f"{_DATA}/mineral_v3_vla_4task/demos_4task_privfree.pt", map_location="cpu")
    ds_rgb, ds_obs, ds_chunk, ds_tid = ds["rgb"], ds["obs"], ds["chunk"], ds["task_id"]

    ckpt = torch.load(sft_dir / "vla_4task_sft.pt", map_location=device, weights_only=False)
    obs_mean = ckpt["obs_mean"].to(device)
    obs_std = ckpt["obs_std"].to(device)
    chunk_scale = ckpt["chunk_scale"].to(device)
    prompts = ckpt["task_prompts"]

    policy = MultiTaskSmolVLAPolicy(
        obs_dim=312, act_dim=27, task_prompts=prompts,
        chunk_size=8, unfreeze_last_k=2, init_std=0.008,
    )
    policy.load_state_dict(ckpt["model"])
    with torch.no_grad():
        policy.log_std.fill_(float(np.log(0.008)))

    # Freeze VLM backbone completely; only train action head (~0.84M params)
    for p in policy.vlm.parameters():
        p.requires_grad = False
    policy.vlm.eval()
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[4-TASK RFT] VLM frozen. Trainable head params: {n_train/1e6:.2f}M", flush=True)

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    # Pre-encode balanced 4-task SFT anchor pool (256 per task = 1024 total)
    with torch.no_grad():
        anc_idxs = []
        for tid in range(4):
            pool = torch.nonzero(ds_tid == tid, as_tuple=False).squeeze(-1)
            anc_idxs.append(pool[torch.randperm(len(pool))[:256]])
        anc_idx = torch.cat(anc_idxs, dim=0)
        anc_vfeat = []
        for s in range(0, len(anc_idx), 32):
            sl = anc_idx[s:s+32]
            anc_vfeat.append(policy.encode_vlm(ds_rgb[sl].to(device), ds_tid[sl].to(device)))
        anc_vfeat = torch.cat(anc_vfeat, dim=0)
        anc_obs = norm_obs(ds_obs[anc_idx].to(device), obs_mean, obs_std)
        anc_chunk = ds_chunk[anc_idx].to(device)

    # Keep all 4 lightweight N=32 GPU envs + renderers resident (~2.5 GiB VRAM total!)
    N = 32
    n_groups, group_size = 4, 8
    exec_steps = 4
    envs = [
        MineralV3Latch16GPUEnvV2(num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=220, rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999),
        MineralV3Multi5GPUEnvV4("keys17", num_envs=N, seed=999),
        MineralV3Multi5GPUEnv("handle13", num_envs=N, seed=999),
        MineralV3Multi5GPUEnvV4("pebble07", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999),
    ]
    renderers = [MultiTaskEGLRenderer(envs[i].solver.mj_model, TASK_NAMES[i], width=224, height=224) for i in range(4)]

    # Baseline deterministic eval across all 4 tasks
    base_evals = [eval_env_fast(policy, envs[i], renderers[i], i, obs_mean, obs_std, chunk_scale, exec_steps=exec_steps) for i in range(4)]
    avg_sr0 = np.mean([r["sr_pct"] for r in base_evals])
    avg_ps0 = np.mean([r["pass_pct"] for r in base_evals])
    print(f"[SFT BASELINE] avg_SR={avg_sr0:.1f}% avg_PASS={avg_ps0:.1f}% | " + " | ".join(f"{r['task']}:{r['sr_pct']:.0f}/{r['pass_pct']:.0f}" for r in base_evals), flush=True)

    opt_rft = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-4)
    rft_rounds = 48  # 12 rounds per task
    clip_eps = 0.2
    kl_coef = 0.04
    sft_anchor_coef = 0.08

    history = [{"phase": "sft_baseline", "avg_sr": avg_sr0, "avg_pass": avg_ps0, "tasks": base_evals}]
    best_key = (avg_ps0, avg_sr0)
    hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")

    for rnd in range(1, rft_rounds + 1):
        t_r0 = time.perf_counter()
        tid = (rnd - 1) % 4
        scene_name = TASK_NAMES[tid]
        env = envs[tid]
        renderer = renderers[tid]
        tid_t = torch.full((N,), tid, dtype=torch.long, device=device)

        policy.eval()
        reset_grouped(env, n_groups, group_size)
        hb.reset(extract_privfree_obs(env))

        fin = torch.zeros(N, dtype=torch.bool, device=device)
        ep_sr = torch.zeros(N, dtype=torch.float32, device=device)
        ep_pass = torch.zeros(N, dtype=torch.float32, device=device)
        ep_pen = torch.zeros(N, dtype=torch.float32, device=device)
        ep_self = torch.zeros(N, dtype=torch.float32, device=device)
        max_lift = torch.zeros(N, dtype=torch.float32, device=device)

        traj_vfeat, traj_obs, traj_act, traj_logp, traj_alive, traj_cpen, traj_cself = [], [], [], [], [], [], []
        max_s = 120 if scene_name == "pebble07" else env.max_steps
        step = 0

        with torch.no_grad():
            while step < max_s and not fin.all():
                alive = ~fin
                rgb = renderer.render_batch_torch(env.q_view, device)
                vfeat = policy.encode_vlm(rgb, tid_t)
                nobs = norm_obs(hb.get(), obs_mean, obs_std)
                q_anchor = get_qcan_indep(env).clone()

                mean, std = policy.forward_from_vfeat(vfeat, nobs)
                dist = torch.distributions.Normal(mean, std)
                raw_chunk = dist.sample()
                logp = dist.log_prob(raw_chunk).sum(dim=(-1, -2))

                c_pen = torch.zeros(N, dtype=torch.float32, device=device)
                c_self = torch.zeros(N, dtype=torch.float32, device=device)
                for k in range(exec_steps):
                    if step >= max_s:
                        break
                    desired = q_anchor + raw_chunk[:, k, :] * chunk_scale
                    act_k = torch.clamp((desired - get_qcan_indep(env)) / env.act_scale, -1.0, 1.0)
                    prev = fin.clone()
                    _, _, term, trunc, ex = env.step(act_k)
                    c_pen = torch.maximum(c_pen, env.step_max_pen_t)
                    c_self = torch.maximum(c_self, env.step_max_self_t)
                    hb.push(extract_privfree_obs(env))
                    if scene_name == "pebble07":
                        cur_lift = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
                        max_lift = torch.maximum(max_lift, cur_lift)
                    step += 1
                    if ex and ((term | trunc) & (~prev)).any():
                        for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                            if not prev[eid]:
                                fin[eid] = True
                                ep_sr[eid] = ex["ep_success"][ki]
                                ep_pass[eid] = ex["ep_phys_pass"][ki]
                                ep_pen[eid] = ex["ep_max_pen_mm"][ki]
                                ep_self[eid] = ex["ep_max_self_n"][ki]
                    if fin.all():
                        break

                traj_vfeat.append(vfeat)
                traj_obs.append(nobs)
                traj_act.append(raw_chunk)
                traj_logp.append(logp)
                traj_alive.append(alive.float())
                traj_cpen.append(c_pen)
                traj_cself.append(c_self)

        ep_pen = torch.where(fin, ep_pen, env.ep_max_pen_mm)
        ep_self = torch.where(fin, ep_self, env.ep_max_self_n)
        if scene_name == "pebble07":
            ep_sr = (max_lift >= 12.0).float()
            ep_pass = ((max_lift >= 12.0) & (ep_pen < 0.80) & (ep_self < 1.00)).float()

        # Per-chunk credit assignment
        C = len(traj_vfeat)
        cpen_t = torch.stack(traj_cpen, dim=0)
        cself_t = torch.stack(traj_cself, dim=0)
        cpen_cr = cpen_t.clone()
        if C > 1:
            cpen_cr[:-1] = torch.maximum(cpen_cr[:-1], 0.7 * cpen_t[1:])

        r_local = -2.5 * torch.clamp(cpen_cr - 0.65, 0.0, 3.0) - 0.5 * torch.clamp(cself_t - 0.40, 0.0, 3.0)
        r_term = 4.0 * ep_pass + 3.5 * ep_sr - 0.8 * torch.clamp(ep_pen - 0.75, 0.0, 3.0)
        chunk_scores = r_local + 0.5 * r_term.unsqueeze(0)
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
        for _ep in range(2):
            perm = valid_idx[torch.randperm(valid_idx.numel(), device=device)]
            for s in range(0, perm.numel(), 64):
                bi = perm[s : s + 64]
                mu_new, std_new = policy.forward_from_vfeat(flat_vfeat[bi], flat_obs[bi])
                new_lp = torch.distributions.Normal(mu_new, std_new).log_prob(flat_act[bi]).sum(dim=(-1, -2))
                with torch.no_grad():
                    mu_ref, std_ref = ref_policy.forward_from_vfeat(flat_vfeat[bi], flat_obs[bi])
                kl_ref = (
                    torch.log(std_ref / (std_new + 1e-8))
                    + (std_new.pow(2) + (mu_new - mu_ref).pow(2)) / (2.0 * std_ref.pow(2) + 1e-8)
                    - 0.5
                ).mean()
                ratio = torch.exp(torch.clamp(new_lp - flat_old_lp[bi], -5.0, 5.0))
                s1 = ratio * flat_adv[bi]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * flat_adv[bi]
                grpo_loss = -torch.min(s1, s2).mean()

                ai = torch.randint(0, len(anc_vfeat), (32,), device=device)
                mu_anc, _ = policy.forward_from_vfeat(anc_vfeat[ai], anc_obs[ai])
                sft_anc = F.smooth_l1_loss(mu_anc, anc_chunk[ai], beta=0.05)

                loss = grpo_loss + kl_coef * kl_ref + sft_anchor_coef * sft_anc
                opt_rft.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt_rft.step()
                with torch.no_grad():
                    policy.log_std.clamp_(np.log(0.005), np.log(0.015))
                kl_vals.append(float(kl_ref.item()))

        rec = dict(
            phase="rft", round=rnd, task=scene_name, dt_s=round(time.perf_counter() - t_r0, 1),
            sr_pct=round(float(ep_sr.mean().item() * 100), 1),
            pass_pct=round(float(ep_pass.mean().item() * 100), 1),
            pen_mm=round(float(ep_pen.mean().item()), 2),
            self_n=round(float(ep_self.mean().item()), 2),
            kl_ref=round(float(np.mean(kl_vals)), 4),
        )
        history.append(rec)
        print(f"[4T-RFT {rnd:2d}/{rft_rounds} | {scene_name:8s}] {rec['dt_s']:4.1f}s | SR={rec['sr_pct']:5.1f}% PASS={rec['pass_pct']:5.1f}% | pen={rec['pen_mm']:4.2f}mm self={rec['self_n']:4.2f}N | kl={rec['kl_ref']:.4f}", flush=True)

        if rnd % 8 == 0 or rnd == rft_rounds:
            evs = [eval_env_fast(policy, envs[i], renderers[i], i, obs_mean, obs_std, chunk_scale, exec_steps=exec_steps) for i in range(4)]
            asr = round(float(np.mean([r["sr_pct"] for r in evs])), 1)
            aps = round(float(np.mean([r["pass_pct"] for r in evs])), 1)
            print(f"  --> [4T DET EVAL rnd {rnd:2d}] avg_SR={asr:.1f}% avg_PASS={aps:.1f}% | " + " | ".join(f"{r['task']}:{r['sr_pct']:.0f}/{r['pass_pct']:.0f}(p={r['pen_mm']:.2f})" for r in evs), flush=True)
            history.append({"phase": f"det_eval_{rnd}", "avg_sr": asr, "avg_pass": aps, "tasks": evs})
            if (aps, asr) > best_key:
                best_key = (aps, asr)
                torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale, "task_names": TASK_NAMES, "task_prompts": prompts, "round": rnd, "evals": evs}, out_dir / "vla_4task_rft_best.pt")
                print(f"  --> [NEW BEST 4-TASK RFT SAVED] avg_PASS={aps:.1f}% avg_SR={asr:.1f}%", flush=True)

    torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale, "task_names": TASK_NAMES, "task_prompts": prompts}, out_dir / "vla_4task_rft_final.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    for r in renderers:
        r.close()


if __name__ == "__main__":
    main()

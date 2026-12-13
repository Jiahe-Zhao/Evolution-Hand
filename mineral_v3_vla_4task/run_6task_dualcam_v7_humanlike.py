"""Unified 6-Task Humanlike Privilege-Free Dual-Camera SmolVLM2-500M (V7):
  - Dataset: demos_6task_dualcam_v7_humanlike.pt (ALL 6 tasks clean humanlike under P0 physics)
  - Stage 1: SFT 7000 steps (unfreeze_last_k=2, balanced 6-task batches)
  - Stage 2: 50-Round Joint-Batch Per-Chunk RFT with:
      * Humanlike anti-hack envs for latch16 (HL-V1), handle13 (20-step hook-hold), fruit02 (20-step opposing-pinch)
      * Opposing-pinch gated fruit02 progress reward (zero tossing loophole!)
      * exec_steps=2 (40ms replanning) on latch16, fruit02, nut15; exec_steps=4 on keys17, handle13, pebble07
      * Frozen VLM backbone + KL anchor + balanced SFT anchor
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


from env_latch16_humanlike import MineralV3Latch16GPUEnvV2 as HumanlikeLatch16Env
from env_humanlike_gpu import MineralV3Multi5GPUEnv as HumanlikeMultiEnv
from env_multi9_gpu import MineralV3Multi5GPUEnv as MineralV3Multi9GPUEnv
from dual_cam_render import DualCamEGLRenderer
from smolvla_dualcam import DualCamMultiTaskSmolVLA
from train_4task_sft import HistoryBufferGPU, norm_obs
from collect_4task_demos import HIST_K, HIST_STRIDE, OBS_C_DIM, extract_privfree_obs, get_qcan_indep
from run_4task_perchunk_rft import reset_grouped

TASK_NAMES = ["latch16", "keys17", "handle13", "pebble07", "fruit02", "nut15"]
NUM_TASKS = 6
EXEC_STEPS_MAP = {0: 2, 1: 4, 2: 4, 3: 4, 4: 2, 5: 2}


def eval_dual_task(policy, env, ren, tid, obs_mean, obs_std, chunk_scale, exec_steps=4, seed=999):
    device = torch.device("cuda:0")
    N = env.num_envs
    scene_name = TASK_NAMES[tid]
    tid_t = torch.full((N,), tid, dtype=torch.long, device=device)

    policy.eval()
    torch.manual_seed(seed)
    env.reset_all()
    hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
    hb.reset(extract_privfree_obs(env))

    fin = torch.zeros(N, dtype=torch.bool, device=device)
    res_sr = torch.zeros(N, dtype=torch.bool, device=device)
    res_pass = torch.zeros(N, dtype=torch.bool, device=device)
    res_pen = torch.zeros(N, dtype=torch.float32, device=device)
    res_self = torch.zeros(N, dtype=torch.float32, device=device)
    max_lift = torch.zeros(N, dtype=torch.float32, device=device)

    max_s = 120 if scene_name == "pebble07" else env.max_steps
    step = 0
    with torch.no_grad():
        while step < max_s and not fin.all():
            hu, wu = ren.render_batch_torch(env.q_view, device)
            nobs = norm_obs(hb.get(), obs_mean, obs_std)
            q_anchor = get_qcan_indep(env).clone()
            mean, _ = policy.forward(hu, wu, nobs, tid_t)

            for k in range(exec_steps):
                if step >= max_s:
                    break
                q_now = get_qcan_indep(env)
                tgt = q_anchor + mean[:, k, :] * chunk_scale
                act = torch.clamp((tgt - q_now) / env.act_scale, -1.0, 1.0)
                prev = fin.clone()
                _, _, term, trunc, ex = env.step(act)
                step += 1
                hb.push(extract_privfree_obs(env))
                if scene_name == "pebble07":
                    cur_l = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
                    max_lift = torch.maximum(max_lift, cur_l)
                if (term | trunc).any():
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


def collect_dual_rollouts(policy, env, ren, tid, obs_mean, obs_std, chunk_scale, n_groups=4, group_size=8, exec_steps=4):
    device = torch.device("cuda:0")
    N = env.num_envs
    scene_name = TASK_NAMES[tid]
    tid_t = torch.full((N,), tid, dtype=torch.long, device=device)

    policy.eval()
    reset_grouped(env, n_groups, group_size)
    hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
    hb.reset(extract_privfree_obs(env))

    fin = torch.zeros(N, dtype=torch.bool, device=device)
    ep_sr = torch.zeros(N, dtype=torch.float32, device=device)
    ep_pass = torch.zeros(N, dtype=torch.float32, device=device)
    ep_pen = torch.zeros(N, dtype=torch.float32, device=device)
    ep_self = torch.zeros(N, dtype=torch.float32, device=device)
    max_lift = torch.zeros(N, dtype=torch.float32, device=device)
    max_lid_deg = torch.zeros(N, dtype=torch.float32, device=device)
    max_fruit_mm = torch.zeros(N, dtype=torch.float32, device=device)
    max_turn_deg = torch.zeros(N, dtype=torch.float32, device=device)

    traj_vfeat, traj_obs, traj_act, traj_logp, traj_alive = [], [], [], [], []
    traj_cpen, traj_cself = [], []
    max_s = 120 if scene_name == "pebble07" else env.max_steps
    step = 0

    with torch.no_grad():
        while step < max_s and not fin.all():
            alive = ~fin
            hu, wu = ren.render_batch_torch(env.q_view, device)
            vfeat = policy.encode_vlm(hu, wu, tid_t)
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
                q_now = get_qcan_indep(env)
                tgt = q_anchor + raw_chunk[:, k, :] * chunk_scale
                act = torch.clamp((tgt - q_now) / env.act_scale, -1.0, 1.0)
                prev = fin.clone()
                _, _, term, trunc, ex = env.step(act)
                step += 1
                hb.push(extract_privfree_obs(env))
                c_pen = torch.maximum(c_pen, env.step_max_pen_t)
                c_self = torch.maximum(c_self, env.step_max_self_t)
                if scene_name == "pebble07":
                    cur_l = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
                    max_lift = torch.maximum(max_lift, cur_l)
                elif scene_name == "latch16":
                    max_lid_deg = torch.maximum(max_lid_deg, env.q_view[:, env.lid_q].abs() * 57.29578)
                elif scene_name == "fruit02":
                    # STRICT anti-toss: ONLY credit fruit lift when enclosed in opposing pinch!
                    fr = env.bq_view[:, env.body_ids["fruit"], :3]
                    th = env.bq_view[:, env.thumb_tip, :3]
                    ix = env.bq_view[:, env.idx_tip, :3]
                    v1, v2 = th - fr, ix - fr
                    d1, d2 = torch.norm(v1, dim=-1), torch.norm(v2, dim=-1)
                    opp_cos = (v1 * v2).sum(dim=-1) / (d1 * d2 + 1e-6)
                    enclosed = (d1 < 0.040) & (d2 < 0.040) & (opp_cos < 0.25)
                    cur_f = torch.where(enclosed, (fr[:, 2] - env.init_key_pos[0, 2]) * 1000.0, torch.zeros_like(d1))
                    max_fruit_mm = torch.maximum(max_fruit_mm, cur_f)
                elif scene_name == "nut15":
                    cur_t = torch.clamp(env.q_view[:, env.joint_q["turn"]] * 57.29578, 0.0, 360.0)
                    max_turn_deg = torch.maximum(max_turn_deg, cur_t)
                if (term | trunc).any():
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

    C = len(traj_vfeat)
    cpen_t = torch.stack(traj_cpen, dim=0)
    cself_t = torch.stack(traj_cself, dim=0)
    cpen_cr = cpen_t.clone()
    if C > 1:
        cpen_cr[:-1] = torch.maximum(cpen_cr[:-1], 0.7 * cpen_t[1:])

    r_local = -2.5 * torch.clamp(cpen_cr - 0.65, 0.0, 3.0) - 0.5 * torch.clamp(cself_t - 0.40, 0.0, 3.0)
    r_prog = torch.zeros(N, dtype=torch.float32, device=device)
    if scene_name == "latch16":
        r_prog = 2.0 * torch.clamp(max_lid_deg / 30.0, 0.0, 1.0)
    elif scene_name == "pebble07":
        r_prog = 1.0 * torch.clamp(max_lift / 12.0, 0.0, 1.0)
    elif scene_name == "fruit02":
        det_b = (env.fruit_attached_t < 0.5).float() if hasattr(env, "fruit_attached_t") else torch.zeros_like(max_fruit_mm)
        r_prog = 1.0 * det_b + 2.0 * torch.clamp(max_fruit_mm / 30.0, 0.0, 1.0)
    elif scene_name == "nut15":
        r_prog = 1.5 * torch.clamp(max_turn_deg / 90.0, 0.0, 1.0)

    r_term = 4.0 * ep_pass + 3.5 * ep_sr + r_prog - 0.8 * torch.clamp(ep_pen - 0.75, 0.0, 3.0)
    chunk_scores = r_local + 0.5 * r_term.unsqueeze(0)
    cs_g = chunk_scores.view(C, n_groups, group_size)
    adv_g = (cs_g - cs_g.mean(dim=2, keepdim=True)) / (cs_g.std(dim=2, keepdim=True) + 1e-4)

    flat_alive = torch.cat(traj_alive, dim=0) > 0.5
    vidx = torch.nonzero(flat_alive, as_tuple=False).squeeze(-1)
    if vidx.numel() > 220:
        vidx = vidx[torch.randperm(vidx.numel(), device=device)[:220]]

    return (
        torch.cat(traj_vfeat, dim=0)[vidx],
        torch.cat(traj_obs, dim=0)[vidx],
        torch.cat(traj_act, dim=0)[vidx],
        torch.cat(traj_logp, dim=0)[vidx],
        adv_g.reshape(C * N)[vidx],
    )


def main():
    out_dir = Path(f"{_DATA}/mineral_v3_vla_4task/runs/dualcam_6task_v7_humanlike_sft7k_rft50")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Preserving previous run: {out_dir}. Choose a fresh EVOLUTION_DATA.")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ds = torch.load(f"{_DATA}/mineral_v3_vla_4task/demos_6task_dualcam_v7_humanlike.pt", map_location="cpu", weights_only=False)
    ds_h, ds_w, ds_obs, ds_chunk, ds_tid = ds["head_u8"], ds["wrist_u8"], ds["obs"], ds["chunk"], ds["task_id"]
    obs_mean = ds["obs_mean"].to(device)
    obs_std = ds["obs_std"].to(device)
    chunk_scale = torch.as_tensor(ds["chunk_scale"], dtype=torch.float32, device=device)
    prompts = ds["task_prompts"]

    task_pools = [torch.nonzero(ds_tid == i, as_tuple=False).squeeze(-1) for i in range(NUM_TASKS)]
    print(f"[DUAL-CAM V7 HUMANLIKE DATA] M={len(ds_h)} | pools={[len(p) for p in task_pools]} | obs=312 (priv-free)", flush=True)

    policy = DualCamMultiTaskSmolVLA(obs_dim=312, act_dim=27, task_prompts=prompts, chunk_size=8, unfreeze_last_k=2, init_std=0.008)
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[DUAL-CAM V7 HUMANLIKE VLA] Loaded | SFT trainable={n_train/1e6:.2f}M", flush=True)

    # ===================== STAGE 1: 6-TASK HUMANLIKE SFT =====================
    sft_steps = 7000
    per_t = [8, 4, 5, 6, 7, 6]  # bs=36 balanced across all 6 tasks (extra weight on fruit02 & pebble07 pinch)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sft_steps, eta_min=1e-5)
    t_sft = time.perf_counter()
    policy.train()
    for step in range(1, sft_steps + 1):
        idx = torch.cat([pool[torch.randint(0, len(pool), (per_t[i],))] for i, pool in enumerate(task_pools)], dim=0)
        hb_rgb = ds_h[idx].to(device, non_blocking=True)
        wb_rgb = ds_w[idx].to(device, non_blocking=True)
        obs_b = norm_obs(ds_obs[idx].to(device, non_blocking=True), obs_mean, obs_std)
        obs_b = obs_b + 0.03 * torch.randn_like(obs_b)
        tid_b = ds_tid[idx].to(device, non_blocking=True)
        tgt_b = ds_chunk[idx].to(device, non_blocking=True)

        mean, _ = policy.forward(hb_rgb, wb_rgb, obs_b, tid_b)
        loss = F.smooth_l1_loss(mean, tgt_b, beta=0.05)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 600 == 0 or step == sft_steps:
            free_b, tot_b = torch.cuda.mem_get_info()
            print(f"[V7 SFT] step {step:4d}/{sft_steps} | loss={loss.item():.6f} | lr={sched.get_last_lr()[0]:.1e} | VRAM={(tot_b-free_b)/1024**3:.2f}G | t={time.perf_counter()-t_sft:.1f}s", flush=True)

    torch.save({
        "model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std,
        "chunk_scale": chunk_scale, "task_names": TASK_NAMES, "task_prompts": prompts,
        "exec_steps_map": EXEC_STEPS_MAP,
    }, out_dir / "vla_dualcam6_v7_sft.pt")

    # Build 6 resident HUMANLIKE GPU envs + DualCam renderers
    N = 32
    envs = [
        HumanlikeLatch16Env(num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=120, rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999),
        MineralV3Multi9GPUEnv("keys17", num_envs=N, seed=999),
        HumanlikeMultiEnv("handle13", num_envs=N, seed=999),
        MineralV3Multi9GPUEnv("pebble07", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999),
        HumanlikeMultiEnv("fruit02", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999),
        MineralV3Multi9GPUEnv("nut15", num_envs=N, seed=999),
    ]
    rens = [DualCamEGLRenderer(envs[i].solver.mj_model, TASK_NAMES[i], width=224, height=224) for i in range(NUM_TASKS)]

    base_evals = [eval_dual_task(policy, envs[i], rens[i], i, obs_mean, obs_std, chunk_scale, exec_steps=EXEC_STEPS_MAP[i]) for i in range(NUM_TASKS)]
    avg_sr0 = round(float(np.mean([r["sr_pct"] for r in base_evals])), 1)
    avg_ps0 = round(float(np.mean([r["pass_pct"] for r in base_evals])), 1)
    print(f"[V7 SFT EVAL] avg_SR={avg_sr0:.1f}% avg_PASS={avg_ps0:.1f}% | " + " | ".join(f"{r['task']}:{r['sr_pct']:.0f}/{r['pass_pct']:.0f}(p={r['pen_mm']:.2f})" for r in base_evals), flush=True)

    # ===================== STAGE 2: 50-ROUND 6-TASK JOINT-BATCH RFT =====================
    for p in policy.vlm.parameters():
        p.requires_grad = False
    policy.view_emb.requires_grad = False
    policy.vlm.eval()
    with torch.no_grad():
        policy.log_std.fill_(float(np.log(0.008)))
    n_rft = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[V7 RFT] VLM frozen. Trainable head={n_rft/1e6:.2f}M | Starting 50 Joint-Batch rounds across 6 humanlike tasks", flush=True)

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    with torch.no_grad():
        anc_idx = torch.cat([pool[torch.randperm(len(pool))[:192]] for pool in task_pools], dim=0)
        anc_vfeat = torch.cat([
            policy.encode_vlm(ds_h[anc_idx[s:s+32]].to(device), ds_w[anc_idx[s:s+32]].to(device), ds_tid[anc_idx[s:s+32]].to(device))
            for s in range(0, len(anc_idx), 32)
        ], dim=0)
        anc_obs = norm_obs(ds_obs[anc_idx].to(device), obs_mean, obs_std)
        anc_chunk = ds_chunk[anc_idx].to(device)

    opt_rft = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=2e-5, weight_decay=1e-4)
    joint_rounds = 50
    clip_eps, kl_coef, sft_anchor_coef = 0.2, 0.10, 0.15
    history = [{"phase": "v7_sft_eval", "round": 0, "avg_sr": avg_sr0, "avg_pass": avg_ps0, "tasks": base_evals}]
    best_pass_key = (avg_ps0, avg_sr0)
    best_sr_key = (avg_sr0, avg_ps0)

    for rnd in range(1, joint_rounds + 1):
        t0 = time.perf_counter()
        vfs, obss, acts, lps, advs = [], [], [], [], []
        for tid in range(NUM_TASKS):
            vf, ob, ac, lp, av = collect_dual_rollouts(policy, envs[tid], rens[tid], tid, obs_mean, obs_std, chunk_scale, exec_steps=EXEC_STEPS_MAP[tid])
            vfs.append(vf); obss.append(ob); acts.append(ac); lps.append(lp); advs.append(av)

        all_vf = torch.cat(vfs, dim=0)
        all_ob = torch.cat(obss, dim=0)
        all_ac = torch.cat(acts, dim=0)
        all_lp = torch.cat(lps, dim=0)
        all_av = torch.cat(advs, dim=0)

        policy.train()
        policy.vlm.eval()
        kls = []
        for _ep in range(2):
            perm = torch.randperm(all_vf.shape[0], device=device)
            for s in range(0, perm.numel(), 64):
                bi = perm[s : s + 64]
                mu_new, std_new = policy.forward_from_vfeat(all_vf[bi], all_ob[bi])
                new_lp = torch.distributions.Normal(mu_new, std_new).log_prob(all_ac[bi]).sum(dim=(-1, -2))
                with torch.no_grad():
                    mu_ref, std_ref = ref_policy.forward_from_vfeat(all_vf[bi], all_ob[bi])
                kl_ref = (
                    torch.log(std_ref / (std_new + 1e-8))
                    + (std_new.pow(2) + (mu_new - mu_ref).pow(2)) / (2.0 * std_ref.pow(2) + 1e-8)
                    - 0.5
                ).mean()
                ratio = torch.exp(torch.clamp(new_lp - all_lp[bi], -5.0, 5.0))
                grpo_loss = -torch.min(ratio * all_av[bi], torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * all_av[bi]).mean()

                ai = torch.randint(0, len(anc_vfeat), (36,), device=device)
                mu_anc, _ = policy.forward_from_vfeat(anc_vfeat[ai], anc_obs[ai])
                sft_anc = F.smooth_l1_loss(mu_anc, anc_chunk[ai], beta=0.05)

                loss = grpo_loss + kl_coef * kl_ref + sft_anchor_coef * sft_anc
                opt_rft.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt_rft.step()
                with torch.no_grad():
                    policy.log_std.clamp_(np.log(0.005), np.log(0.012))
                kls.append(float(kl_ref.item()))

        kl_m = round(float(np.mean(kls)), 4)
        if rnd % 2 == 0 or rnd == 1 or rnd == joint_rounds:
            evs = [eval_dual_task(policy, envs[i], rens[i], i, obs_mean, obs_std, chunk_scale, exec_steps=EXEC_STEPS_MAP[i]) for i in range(NUM_TASKS)]
            asr = round(float(np.mean([r["sr_pct"] for r in evs])), 1)
            aps = round(float(np.mean([r["pass_pct"] for r in evs])), 1)
            print(f"[V7 RFT {rnd:2d}/{joint_rounds}] {time.perf_counter()-t0:4.1f}s | kl={kl_m:.4f} | avg_SR={asr:.1f}% avg_PASS={aps:.1f}% | " + " | ".join(f"{r['task']}:{r['sr_pct']:.0f}/{r['pass_pct']:.0f}(p={r['pen_mm']:.2f})" for r in evs), flush=True)
            history.append({"phase": f"v7_rft_{rnd}", "round": rnd, "kl": kl_m, "avg_sr": asr, "avg_pass": aps, "tasks": evs})
            if (aps, asr) > best_pass_key:
                best_pass_key = (aps, asr)
                torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale, "task_names": TASK_NAMES, "task_prompts": prompts, "exec_steps_map": EXEC_STEPS_MAP}, out_dir / "vla_dualcam6_v7_rft_best_pass.pt")
            if (asr, aps) > best_sr_key:
                best_sr_key = (asr, aps)
                torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale, "task_names": TASK_NAMES, "task_prompts": prompts, "exec_steps_map": EXEC_STEPS_MAP}, out_dir / "vla_dualcam6_v7_rft_best_sr.pt")
        else:
            print(f"[V7 RFT {rnd:2d}/{joint_rounds}] {time.perf_counter()-t0:4.1f}s | kl={kl_m:.4f} (rollout+update)", flush=True)

    torch.save({"model": policy.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale, "task_names": TASK_NAMES, "task_prompts": prompts, "exec_steps_map": EXEC_STEPS_MAP}, out_dir / "vla_dualcam6_v7_rft_final.pt")
    json.dump(history, open(out_dir / "history.json", "w"), indent=2)
    print(f"[DONE V7 HUMANLIKE 50-RND RFT] best_pass={best_pass_key} | best_sr={best_sr_key}", flush=True)


if __name__ == "__main__":
    main()

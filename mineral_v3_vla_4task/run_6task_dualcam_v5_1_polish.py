"""Dual-Cam V5.1 6-Task Polish:
Resume from V5 best_pass checkpoint (no SFT rerun needed!) and run 30 rounds of Joint-Batch
Per-Chunk RFT with finer closed-loop replanning (exec_steps=2 = 40ms) on latch16, fruit02, and nut15
(short-horizon / tight-contact tasks) to slash fruit02 & nut15 penetration into STRICT PASS!
"""
import os
os.environ['MUJOCO_GL'] = 'egl'

import copy, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/home/zjh/mineral_v3_rl_latch16')
sys.path.insert(0, '/home/zjh/mineral_v3_rl_multi5')
sys.path.insert(0, '/home/zjh/mineral_v3_vla_4task')

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from env_multi5_gpu import MineralV3Multi5GPUEnv
from env_multi9_gpu import MineralV3Multi5GPUEnv as MineralV3Multi9GPUEnv
from dual_cam_render import DualCamEGLRenderer
from smolvla_dualcam import DualCamMultiTaskSmolVLA
from train_4task_sft import norm_obs
from run_6task_dualcam_v5 import TASK_NAMES, NUM_TASKS, eval_dual_task, collect_dual_rollouts

EXEC_STEPS_MAP = {0: 2, 1: 4, 2: 4, 3: 4, 4: 2, 5: 2}  # latch16, fruit02, nut15 -> exec_steps=2 (40ms!)


def main():
    out_dir = Path('/home/zjh/mineral_v3_vla_4task/runs/dualcam_6task_v5_1_exec2_polish')
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')

    ds = torch.load('/home/zjh/mineral_v3_vla_4task/demos_6task_dualcam_v5.pt', map_location='cpu', weights_only=False)
    ds_h, ds_w, ds_obs, ds_chunk, ds_tid = ds['head_u8'], ds['wrist_u8'], ds['obs'], ds['chunk'], ds['task_id']
    obs_mean = ds['obs_mean'].to(device)
    obs_std = ds['obs_std'].to(device)
    chunk_scale = torch.as_tensor(ds['chunk_scale'], dtype=torch.float32, device=device)
    prompts = ds['task_prompts']
    task_pools = [torch.nonzero(ds_tid == i, as_tuple=False).squeeze(-1) for i in range(NUM_TASKS)]

    # Load V5 best_pass checkpoint (resume directly into RFT polish!)
    v5_ckpt_path = '/home/zjh/mineral_v3_vla_4task/runs/dualcam_6task_v5_p0_sft6k_rft50/vla_dualcam6_rft_best_pass.pt'
    ckpt = torch.load(v5_ckpt_path, map_location=device, weights_only=False)
    policy = DualCamMultiTaskSmolVLA(obs_dim=312, act_dim=27, task_prompts=prompts, chunk_size=8, unfreeze_last_k=2, init_std=0.008)
    policy.load_state_dict(ckpt['model'])

    # Freeze VLM, train action head only
    for p in policy.vlm.parameters():
        p.requires_grad = False
    policy.view_emb.requires_grad = False
    policy.vlm.eval()
    with torch.no_grad():
        policy.log_std.fill_(float(np.log(0.008)))

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    N = 32
    envs = [
        MineralV3Latch16GPUEnvV2(num_envs=N, side='left', sim_dt=0.001, substeps=20, max_steps=120, rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999),
        MineralV3Multi9GPUEnv('keys17', num_envs=N, seed=999),
        MineralV3Multi5GPUEnv('handle13', num_envs=N, seed=999),
        MineralV3Multi9GPUEnv('pebble07', num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999),
        MineralV3Multi9GPUEnv('fruit02', num_envs=N, seed=999),
        MineralV3Multi9GPUEnv('nut15', num_envs=N, seed=999),
    ]
    rens = [DualCamEGLRenderer(envs[i].solver.mj_model, TASK_NAMES[i], width=224, height=224) for i in range(NUM_TASKS)]

    # Zero-shot eval with new exec_steps=2 on fruit02 & nut15!
    base_evals = [eval_dual_task(policy, envs[i], rens[i], i, obs_mean, obs_std, chunk_scale, exec_steps=EXEC_STEPS_MAP[i]) for i in range(NUM_TASKS)]
    avg_sr0 = round(float(np.mean([r['sr_pct'] for r in base_evals])), 1)
    avg_ps0 = round(float(np.mean([r['pass_pct'] for r in base_evals])), 1)
    print(f'[V5.1 ZERO-SHOT exec2] avg_SR={avg_sr0:.1f}% avg_PASS={avg_ps0:.1f}% | ' + ' | '.join(f"{r['task']}:{r['sr_pct']:.0f}/{r['pass_pct']:.0f}(p={r['pen_mm']:.2f})" for r in base_evals), flush=True)

    # Pre-encode balanced 6-task SFT anchor pool (192/task = 1152)
    with torch.no_grad():
        anc_idx = torch.cat([pool[torch.randperm(len(pool))[:192]] for pool in task_pools], dim=0)
        anc_vfeat = torch.cat([
            policy.encode_vlm(ds_h[anc_idx[s:s+32]].to(device), ds_w[anc_idx[s:s+32]].to(device), ds_tid[anc_idx[s:s+32]].to(device))
            for s in range(0, len(anc_idx), 32)
        ], dim=0)
        anc_obs = norm_obs(ds_obs[anc_idx].to(device), obs_mean, obs_std)
        anc_chunk = ds_chunk[anc_idx].to(device)

    opt_rft = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=2e-5, weight_decay=1e-4)
    joint_rounds = 30
    clip_eps, kl_coef, sft_anchor_coef = 0.2, 0.08, 0.12
    history = [{'phase': 'v5_1_zeroshot_exec2', 'round': 0, 'avg_sr': avg_sr0, 'avg_pass': avg_ps0, 'tasks': base_evals}]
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
            asr = round(float(np.mean([r['sr_pct'] for r in evs])), 1)
            aps = round(float(np.mean([r['pass_pct'] for r in evs])), 1)
            print(f'[V5.1 RFT {rnd:2d}/{joint_rounds}] {time.perf_counter()-t0:4.1f}s | kl={kl_m:.4f} | avg_SR={asr:.1f}% avg_PASS={aps:.1f}% | ' + ' | '.join(f"{r['task']}:{r['sr_pct']:.0f}/{r['pass_pct']:.0f}(p={r['pen_mm']:.2f})" for r in evs), flush=True)
            history.append({'phase': f'v5_1_rft_{rnd}', 'round': rnd, 'kl': kl_m, 'avg_sr': asr, 'avg_pass': aps, 'tasks': evs})
            if (aps, asr) > best_pass_key:
                best_pass_key = (aps, asr)
                torch.save({'model': policy.state_dict(), 'obs_mean': obs_mean, 'obs_std': obs_std, 'chunk_scale': chunk_scale, 'task_names': TASK_NAMES, 'task_prompts': prompts}, out_dir / 'vla_dualcam6_v5_1_best_pass.pt')
            if (asr, aps) > best_sr_key:
                best_sr_key = (asr, aps)
                torch.save({'model': policy.state_dict(), 'obs_mean': obs_mean, 'obs_std': obs_std, 'chunk_scale': chunk_scale, 'task_names': TASK_NAMES, 'task_prompts': prompts}, out_dir / 'vla_dualcam6_v5_1_best_sr.pt')
        else:
            print(f'[V5.1 RFT {rnd:2d}/{joint_rounds}] {time.perf_counter()-t0:4.1f}s | kl={kl_m:.4f} (rollout+update)', flush=True)

    torch.save({'model': policy.state_dict(), 'obs_mean': obs_mean, 'obs_std': obs_std, 'chunk_scale': chunk_scale, 'task_names': TASK_NAMES, 'task_prompts': prompts}, out_dir / 'vla_dualcam6_v5_1_final.pt')
    json.dump(history, open(out_dir / 'history.json', 'w'), indent=2)
    print(f'[DONE V5.1 30-RND POLISH] best_pass={best_pass_key} | best_sr={best_sr_key}', flush=True)
    for r in rens:
        r.close()


if __name__ == '__main__':
    main()

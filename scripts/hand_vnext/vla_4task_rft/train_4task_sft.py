"""Stage 1: Unified Privilege-Free 4-Task SmolVLM2-500M SFT + 4-Task Closed-Loop Eval."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ["MUJOCO_GL"] = "egl"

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


def norm_obs(obs_h: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return torch.clamp((obs_h - mean) / std, -10.0, 10.0)


class HistoryBufferGPU:
    def __init__(self, n_envs: int, c_dim: int, k: int = HIST_K, stride: int = HIST_STRIDE, device="cuda:0"):
        self.k = k
        self.stride = stride
        self.max_len = (k - 1) * stride + 1
        self.buf = torch.zeros((self.max_len, n_envs, c_dim), dtype=torch.float32, device=device)

    def reset(self, obs_c0: torch.Tensor):
        self.buf[:] = obs_c0.unsqueeze(0)

    def push(self, obs_c: torch.Tensor):
        self.buf[:-1] = self.buf[1:].clone()
        self.buf[-1] = obs_c

    def get(self) -> torch.Tensor:
        idxs = [self.max_len - 1 - i * self.stride for i in reversed(range(self.k))]
        return torch.cat([self.buf[i] for i in idxs], dim=-1)


@torch.no_grad()
def eval_one_task(policy, task_id: int, obs_mean, obs_std, chunk_scale, n_envs=32, exec_steps=4, seed=999):
    policy.eval()
    device = torch.device("cuda:0")
    scene_name = TASK_NAMES[task_id]
    if scene_name == "latch16":
        env = MineralV3Latch16GPUEnvV2(
            num_envs=n_envs, side="left", sim_dt=0.001, substeps=20, max_steps=220,
            rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=seed,
        )
    elif scene_name == "keys17":
        env = MineralV3Multi5GPUEnvV4("keys17", num_envs=n_envs, seed=seed)
    elif scene_name == "handle13":
        env = MineralV3Multi5GPUEnv("handle13", num_envs=n_envs, seed=seed)
    elif scene_name == "pebble07":
        env = MineralV3Multi5GPUEnvV4("pebble07", num_envs=n_envs, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=seed)
    renderer = MultiTaskEGLRenderer(env.solver.mj_model, scene_name, width=224, height=224)

    torch.manual_seed(seed)
    env.reset_all()
    hb = HistoryBufferGPU(n_envs, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
    hb.reset(extract_privfree_obs(env))
    tid_t = torch.full((n_envs,), task_id, dtype=torch.long, device=device)

    fin = torch.zeros(n_envs, dtype=torch.bool, device=device)
    res_sr = torch.zeros(n_envs, dtype=torch.bool, device=device)
    res_pass = torch.zeros(n_envs, dtype=torch.bool, device=device)
    res_pen = torch.zeros(n_envs, dtype=torch.float32, device=device)
    res_self = torch.zeros(n_envs, dtype=torch.float32, device=device)
    res_len = torch.zeros(n_envs, dtype=torch.int32, device=device)
    max_lift = torch.zeros(n_envs, dtype=torch.float32, device=device)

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
                        res_len[eid] = step
            if fin.all():
                break

    if scene_name == "pebble07":
        # Use official >=12mm pebble lift criterion
        res_sr = max_lift >= 12.0
        res_pen = torch.where(fin, res_pen, env.ep_max_pen_mm)
        res_self = torch.where(fin, res_self, env.ep_max_self_n)
        res_pass = res_sr & (res_pen < 0.80) & (res_self < 1.00)
        res_len = torch.where(fin, res_len, torch.full_like(res_len, max_s))
    else:
        res_pen = torch.where(fin, res_pen, env.ep_max_pen_mm)
        res_self = torch.where(fin, res_self, env.ep_max_self_n)
        res_len = torch.where(fin, res_len, torch.full_like(res_len, max_s))

    out = dict(
        task=scene_name, n=n_envs,
        sr_pct=round(float(res_sr.float().mean().item() * 100), 1),
        pass_pct=round(float(res_pass.float().mean().item() * 100), 1),
        pen_mm=round(float(res_pen.mean().item()), 3),
        self_n=round(float(res_self.mean().item()), 3),
        len_steps=round(float(res_len.float().mean().item()), 1),
    )
    if scene_name == "pebble07":
        out["mean_lift_mm"] = round(float(max_lift.mean().item()), 1)
    renderer.close(); del env; torch.cuda.empty_cache()
    return out


def main():
    out_dir = Path(f"{_DATA}/mineral_v3_vla_4task/runs/sft_4task_privfree_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ds = torch.load(f"{_DATA}/mineral_v3_vla_4task/demos_4task_privfree.pt", map_location="cpu")
    ds_rgb = ds["rgb"]
    ds_obs = ds["obs"]
    ds_chunk = ds["chunk"]
    ds_tid = ds["task_id"]
    obs_mean = ds["obs_mean"].to(device)
    obs_std = ds["obs_std"].to(device)
    chunk_scale = ds["chunk_scale"].to(device)
    prompts = ds["task_prompts"]

    # Precompute per-task index pools for balanced sampling (8 samples/task = 32 batch)
    task_pools = [torch.nonzero(ds_tid == i, as_tuple=False).squeeze(-1) for i in range(4)]
    print(f"[DATA 4-TASK] M={len(ds_rgb)} | pools={[len(p) for p in task_pools]} | obs={ds_obs.shape[1]} (priv-free)", flush=True)

    t0 = time.perf_counter()
    policy = MultiTaskSmolVLAPolicy(
        obs_dim=ds_obs.shape[1], act_dim=27, task_prompts=prompts,
        chunk_size=8, unfreeze_last_k=2, init_std=0.006,
    )
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[VLA 4-TASK] Loaded in {time.perf_counter()-t0:.1f}s | trainable={n_train/1e6:.2f}M", flush=True)

    sft_steps = 3600
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sft_steps, eta_min=1e-5)

    t_sft = time.perf_counter()
    policy.train()
    for step in range(1, sft_steps + 1):
        # Balanced batch: 8 samples from each of the 4 tasks
        idx_list = [pool[torch.randint(0, len(pool), (8,))] for pool in task_pools]
        idx = torch.cat(idx_list, dim=0)
        rgb_b = ds_rgb[idx].to(device, non_blocking=True)
        obs_b = norm_obs(ds_obs[idx].to(device, non_blocking=True), obs_mean, obs_std)
        obs_b = obs_b + 0.03 * torch.randn_like(obs_b)  # DART noise augmentation
        tid_b = ds_tid[idx].to(device, non_blocking=True)
        tgt_b = ds_chunk[idx].to(device, non_blocking=True)

        mean, _ = policy.forward(rgb_b, obs_b, tid_b)
        loss = F.smooth_l1_loss(mean, tgt_b, beta=0.05)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 600 == 0 or step == sft_steps:
            free_b, tot_b = torch.cuda.mem_get_info()
            print(f"[4-TASK SFT] step {step:4d}/{sft_steps} | mse={loss.item():.6f} | lr={sched.get_last_lr()[0]:.1e} | VRAM={(tot_b-free_b)/1024**3:.2f}G | t={time.perf_counter()-t_sft:.1f}s", flush=True)

    ckpt_path = out_dir / "vla_4task_sft.pt"
    torch.save({
        "model": policy.state_dict(),
        "obs_mean": obs_mean, "obs_std": obs_std, "chunk_scale": chunk_scale,
        "task_names": TASK_NAMES, "task_prompts": prompts,
    }, ckpt_path)
    print(f"[SAVED SFT] {ckpt_path}", flush=True)

    # Evaluate ALL 4 tasks deterministically (privilege-free closed-loop!)
    results = []
    for tid in range(4):
        r = eval_one_task(policy, tid, obs_mean, obs_std, chunk_scale, n_envs=32, exec_steps=4, seed=999)
        results.append(r)
        print(f"[EVAL 4-TASK SFT | {r['task']:8s}] SR={r['sr_pct']:5.1f}% | PASS={r['pass_pct']:5.1f}% | pen={r['pen_mm']:.3f}mm self={r['self_n']:.3f}N len={r['len_steps']:.1f}", flush=True)
    (out_dir / "sft_eval.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

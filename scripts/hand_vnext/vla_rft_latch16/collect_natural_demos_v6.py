"""Collect 192 randomized natural Mineral v3 Scene 16 demos:
- Drop noisy qd_can (31:62), time_left (93), cur_target_can (94:121)
- Keep smooth q_can (0:31) + geometry (62:93) + tanh-compressed tactile (121:153) = 94D/frame
- 4-frame history (stride=4) -> 376D
- Floor obs_std >= 0.05 to eliminate 10-sigma OOD spikes on near-constant joints & sparse tactile
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ["MUJOCO_GL"] = "egl"

import time
import numpy as np
import torch

sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_rft")

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from fast_render import FastLatchEGLRenderer
from collect_natural_demos import build_natural_waypoints, eval_natural_target

# 31 (q_can) + 31 (tips/bolt/lid geom) + 32 (tactile) = 94D
SMOOTH_IDX = list(range(0, 31)) + list(range(62, 93))
TACTILE_IDX = list(range(121, 153))
OBS_C_DIM = len(SMOOTH_IDX) + len(TACTILE_IDX)  # 94
HIST_K = 4
HIST_STRIDE = 4


def strip_obs_v6(obs: torch.Tensor) -> torch.Tensor:
    smooth = obs[:, SMOOTH_IDX]
    tac = torch.tanh(obs[:, TACTILE_IDX])  # bounded [-1, 1], smooth contact encoding
    return torch.cat([smooth, tac], dim=-1)


def main():
    t0 = time.perf_counter()
    N = 192
    H = 8
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=260,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=42,
    )
    renderer = FastLatchEGLRenderer(env.solver.mj_model, width=224, height=224)

    init_tip = env.init_tip.cpu().numpy().astype(np.float64)
    B_inv_np = env.B_inv.cpu().numpy().astype(np.float64)
    pts = build_natural_waypoints(init_tip)
    indep_idx_np = env.indep_idx.cpu().numpy()

    chunk_scale = torch.full((env.act_dim,), 0.50, dtype=torch.float32)
    chunk_scale[0:3] = 0.05
    chunk_scale[3:6] = 0.10

    obs = env.reset_all()
    finished = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    phys_passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    ep_pen = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    ep_self = torch.zeros(N, dtype=torch.float32, device="cuda:0")

    all_rgb, all_obs_c, all_qcan, all_tgt = [], [], [], []

    for step in range(250):
        t_s = step * 0.02
        tgt_all = eval_natural_target(t_s, pts, init_tip, B_inv_np, env.action_names)
        tgt_indep = torch.tensor(tgt_all[indep_idx_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)

        q_can = (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        # Render every 3 steps to keep dataset compact (~9500 samples, ~1.4GB RAM) while covering 192 demos
        rgb_u8 = renderer.render_batch_torch(env.q_view, torch.device("cpu")) if (step % 3 == 0) else None
        all_rgb.append(rgb_u8)
        all_obs_c.append(strip_obs_v6(obs).detach().cpu())
        all_qcan.append(q_can.detach().cpu())
        all_tgt.append(tgt_indep.detach().cpu())

        prev_fin = finished.clone()
        obs, _, term, trunc, ex = env.step(act)
        just_done = (term | trunc) & (~prev_fin)
        if just_done.any():
            done_ids = torch.nonzero(term | trunc, as_tuple=False).squeeze(-1)
            for k_i, eid in enumerate(done_ids.tolist()):
                if not prev_fin[eid]:
                    finished[eid] = True
                    passed[eid] = bool(ex["ep_success"][k_i].item() > 0.5)
                    phys_passed[eid] = bool(ex["ep_phys_pass"][k_i].item() > 0.5)
                    ep_len[eid] = step + 1
                    ep_pen[eid] = ex["ep_max_pen_mm"][k_i]
                    ep_self[eid] = ex["ep_max_self_n"][k_i]
        if finished.all():
            break

    pass_ids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    print(
        f"[COLLECT v6] {len(pass_ids)}/{N} natural demos (strict phys_pass={int(phys_passed.sum().item())}/{N}) in {time.perf_counter()-t0:.1f}s | "
        f"mean_pen={ep_pen[passed].mean().item():.2f}mm mean_self={ep_self[passed].mean().item():.2f}N "
        f"mean_len={ep_len[passed].float().mean().item():.1f}steps",
        flush=True,
    )

    ds_rgb, ds_obs, ds_chunk = [], [], []
    for eid in pass_ids:
        L = int(ep_len[eid].item())
        for t in range(0, L, 3):
            if all_rgb[t] is None:
                continue
            hist = [all_obs_c[max(0, t - i * HIST_STRIDE)][eid] for i in reversed(range(HIST_K))]
            q_anchor = all_qcan[t][eid]
            chunk = [(all_tgt[min(t + k, L - 1)][eid] - q_anchor) / chunk_scale for k in range(H)]
            ds_rgb.append(all_rgb[t][eid])
            ds_obs.append(torch.cat(hist, dim=-1))
            ds_chunk.append(torch.stack(chunk, dim=0))

    ds_rgb = torch.stack(ds_rgb, dim=0)
    ds_obs = torch.stack(ds_obs, dim=0)
    ds_chunk = torch.stack(ds_chunk, dim=0)
    obs_mean = ds_obs.mean(dim=0)
    obs_std = ds_obs.std(dim=0).clamp(min=0.05)  # KEY FIX: floor >= 0.05 prevents 10-sigma OOD blowups!

    out_path = Path(f"{_DATA}/mineral_v3_vla_rft/demos_natural_vla_v6.pt")
    torch.save(
        {
            "rgb": ds_rgb,
            "obs": ds_obs,
            "chunk": ds_chunk,
            "chunk_scale": chunk_scale,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "num_demos": len(pass_ids),
            "chunk_size": H,
            "hist_k": HIST_K,
            "hist_stride": HIST_STRIDE,
            "obs_c_dim": OBS_C_DIM,
        },
        out_path,
    )
    print(f"[SAVED v6] {out_path}: M={len(ds_rgb)} samples | obs_dim={ds_obs.shape[1]} | min_std={obs_std.min():.3f} | chunk abs_max={ds_chunk.abs().max():.2f}", flush=True)
    renderer.close()


if __name__ == "__main__":
    main()

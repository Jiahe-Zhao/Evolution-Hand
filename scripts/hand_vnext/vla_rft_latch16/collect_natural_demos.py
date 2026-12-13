"""Collect 64 randomized natural Mineral v3 Scene 16 demos with chunk-relative target positions (SmolVLA/ACT format)."""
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


def smooth(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def build_natural_waypoints(init_tip: np.ndarray):
    pts = [
        (0.00, init_tip, "preshape"),
        (0.40, init_tip, "approach_bolt"),
        (0.80, np.array([-0.167, 0.020, 0.112]), "lower_to_bolt"),
        (1.10, np.array([-0.167, 0.020, 0.094]), "push_bolt"),
        (1.65, np.array([-0.167, 0.036, 0.094]), "retract_bolt"),
        (1.95, np.array([-0.133, 0.036, 0.096]), "move_to_pull"),
        (2.25, np.array([-0.133, -0.002, 0.091]), "enter_pull"),
        (2.55, np.array([-0.153, -0.002, 0.092]), "pull_lid"),
    ]
    t0 = 2.55
    for k, ang in enumerate(np.linspace(0.0, 78.0, 11)):
        if k == 0:
            continue
        th = np.deg2rad(ang)
        pos = np.array([
            -0.202 + 0.049 * np.cos(th) - 0.019 * np.sin(th),
            -0.002,
            0.078 + 0.049 * np.sin(th) + 0.020 * np.cos(th),
        ])
        pts.append((t0 + 0.145 * k, pos, "pull_lid"))
    return pts


def eval_natural_target(t_s: float, pts, init_tip, B_inv_np, action_names):
    n_all = len(action_names)
    preshape = np.zeros(n_all, dtype=np.float32)
    for digit in (3, 4, 5):
        for j, val in enumerate((0.45, 0.45, 0.25), 1):
            preshape[action_names.index(f"digit_{digit}_flex_{j}")] = val

    target = preshape.copy()
    if t_s < 0.40:
        target *= smooth(t_s / 0.40)
        dst = init_tip
    else:
        dst = pts[-1][1]
        for (ta, pa, _), (tb, pb, _) in zip(pts, pts[1:]):
            if ta <= t_s <= tb:
                u = smooth((t_s - ta) / max(tb - ta, 1e-6))
                dst = pa + (pb - pa) * u
                break
    d_world = dst - init_tip
    if t_s >= 2.55:
        u_hook = smooth((t_s - 2.55) / 1.45)
        target[action_names.index("digit_2_flex_1")] = 0.70 * u_hook
        target[action_names.index("digit_2_flex_2")] = 0.55 * u_hook
        target[action_names.index("digit_2_flex_3")] = 0.40 * u_hook
        d_world = d_world + np.array([-0.062 * u_hook, 0.0, -0.018 * u_hook])
    target[0:3] = B_inv_np @ d_world
    return target


def main():
    t0 = time.perf_counter()
    N = 64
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
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    ep_pen = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    ep_self = torch.zeros(N, dtype=torch.float32, device="cuda:0")

    all_rgb, all_obs, all_qcan, all_tgt = [], [], [], []

    for step in range(250):
        t_s = step * 0.02
        tgt_all = eval_natural_target(t_s, pts, init_tip, B_inv_np, env.action_names)
        tgt_indep = torch.tensor(tgt_all[indep_idx_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)

        q_can = (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        rgb_u8 = renderer.render_batch_torch(env.q_view, torch.device("cpu")) if (step % 2 == 0) else None
        all_rgb.append(rgb_u8)
        all_obs.append(obs.detach().cpu())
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
                    ep_len[eid] = step + 1
                    ep_pen[eid] = ex["ep_max_pen_mm"][k_i]
                    ep_self[eid] = ex["ep_max_self_n"][k_i]
        if finished.all():
            break

    pass_ids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    print(
        f"[COLLECT] {len(pass_ids)}/{N} natural demos in {time.perf_counter()-t0:.1f}s | "
        f"mean_pen={ep_pen[passed].mean().item():.2f}mm mean_self={ep_self[passed].mean().item():.2f}N "
        f"mean_len={ep_len[passed].float().mean().item():.1f}steps",
        flush=True,
    )

    # Build chunk-relative target positions: (tgt(t+k) - q_can(t)) / chunk_scale
    ds_rgb, ds_obs, ds_chunk = [], [], []
    for eid in pass_ids:
        L = int(ep_len[eid].item())
        for t in range(0, L, 2):
            if all_rgb[t] is None:
                continue
            q_anchor = all_qcan[t][eid]
            chunk = []
            for k in range(H):
                idx = min(t + k, L - 1)
                chunk.append((all_tgt[idx][eid] - q_anchor) / chunk_scale)
            ds_rgb.append(all_rgb[t][eid])
            ds_obs.append(all_obs[t][eid])
            ds_chunk.append(torch.stack(chunk, dim=0))

    ds_rgb = torch.stack(ds_rgb, dim=0)
    ds_obs = torch.stack(ds_obs, dim=0)
    ds_chunk = torch.stack(ds_chunk, dim=0)
    obs_mean = ds_obs.mean(dim=0)
    obs_std = ds_obs.std(dim=0).clamp(min=1e-4)

    out_path = Path(f"{_DATA}/mineral_v3_vla_rft/demos_natural_vla.pt")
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
        },
        out_path,
    )
    print(f"[SAVED] {out_path}: M={len(ds_rgb)} chunk-relative samples | chunk abs_max={ds_chunk.abs().max():.2f}", flush=True)
    renderer.close()


if __name__ == "__main__":
    main()

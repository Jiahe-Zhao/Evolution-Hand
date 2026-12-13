"""Collect unified, privilege-free 4-task demos for Multi-Task SmolVLM2-500M VLA:
  0: latch16  (16 拨闩开盖) - natural waypoint demos (or PPO V2.2 expert)
  1: keys17   (17 多指按键) - PPO V5 expert (100.0% strict PASS)
  2: handle13 (13 活动提梁) - PPO V3 expert (93.8% strict PASS)
  3: pebble07 (07 浅盘捏石) - Mineral v3 candidate.json opposing pinch-and-lift

Unified Privilege-Free State (78D/frame x 4 frames = 312D):
  q_can (31D) + fingertips FK (15D) + tanh(tactile) (32D)  -- ZERO privileged object GT!
High-Contrast Studio RGB (224x224x3) + Per-Task Language Prompt!
"""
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
from PIL import Image, ImageDraw

sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_multi5")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_rft")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_4task")

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from env_multi5_gpu import MineralV3Multi5GPUEnv
from env_multi5_gpu_v4 import MineralV3Multi5GPUEnv as MineralV3Multi5GPUEnvV4
from train_ppo_multi5 import ActorCritic
from fast_render_4task import MultiTaskEGLRenderer
from collect_natural_demos import build_natural_waypoints, eval_natural_target
import newton

TASK_PROMPTS = [
    "Slide the latch bolt open and lift the box lid.",
    "Press all four keys down cleanly.",
    "Grasp the hinged bail handle and lift the container.",
    "Pinch the target pebble between thumb and index finger and lift it.",
]
TASK_NAMES = ["latch16", "keys17", "handle13", "pebble07"]

HIST_K = 4
HIST_STRIDE = 2  # 2 steps = 0.04s spacing (works for both 0.5s PPO skills & 2.5s natural skills)
H = 8
OBS_C_DIM = 78   # 31 q_can + 15 tips + 32 tanh(tactile)

CHUNK_SCALE = torch.full((27,), 0.50, dtype=torch.float32)
CHUNK_SCALE[0:3] = 0.05
CHUNK_SCALE[3:6] = 0.10


def extract_privfree_obs(env) -> torch.Tensor:
    """Unified 78D privilege-free observation identical across ALL Mineral v3 scenes!"""
    q_can = env.q_view[:, env.action_indices] * env.signs  # (N, 31)
    tips = (env.bq_view[:, env.tip_body_ids, :3] - env.init_tip) * 10.0  # (N, 5, 3)
    tac = torch.tanh(env.last_tactile_obs)  # (N, 32)
    return torch.nan_to_num(
        torch.cat([q_can, tips.reshape(env.num_envs, -1), tac], dim=-1),
        nan=0.0, posinf=10.0, neginf=-10.0,
    )


def get_qcan_indep(env) -> torch.Tensor:
    return (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]


def pack_episodes(all_rgb, all_obs_c, all_qcan, all_tgt, pass_ids, ep_len, task_id, stride_t, max_demos=160):
    ds_rgb, ds_obs, ds_chunk, ds_tid = [], [], [], []
    use_ids = pass_ids[:max_demos]
    for eid in use_ids:
        L = int(ep_len[eid].item())
        for t in range(0, L, stride_t):
            if all_rgb[t] is None:
                continue
            hist = [all_obs_c[max(0, t - i * HIST_STRIDE)][eid] for i in reversed(range(HIST_K))]
            q_anchor = all_qcan[t][eid]
            chunk = [torch.clamp((all_tgt[min(t + k, L - 1)][eid] - q_anchor) / CHUNK_SCALE, -3.0, 3.0) for k in range(H)]
            ds_rgb.append(all_rgb[t][eid])
            ds_obs.append(torch.cat(hist, dim=-1))
            ds_chunk.append(torch.stack(chunk, dim=0))
            ds_tid.append(task_id)
    return ds_rgb, ds_obs, ds_chunk, ds_tid


def collect_latch16(preview_imgs):
    t0 = time.perf_counter()
    N = 160
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=220,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=101,
    )
    renderer = MultiTaskEGLRenderer(env.solver.mj_model, "latch16", width=224, height=224)
    init_tip = env.init_tip.cpu().numpy().astype(np.float64)
    B_inv_np = env.B_inv.cpu().numpy().astype(np.float64)
    pts = build_natural_waypoints(init_tip)
    indep_np = env.indep_idx.cpu().numpy()

    env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    all_rgb, all_obs_c, all_qcan, all_tgt = [], [], [], []

    for step in range(210):
        tgt_all = eval_natural_target(step * 0.02, pts, init_tip, B_inv_np, env.action_names)
        tgt_indep = torch.tensor(tgt_all[indep_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        rgb_u8 = renderer.render_batch_torch(env.q_view, torch.device("cpu")) if (step % 4 == 0) else None
        if step == 48 and rgb_u8 is not None:
            preview_imgs["latch16"] = rgb_u8[0].permute(1, 2, 0).numpy()
        all_rgb.append(rgb_u8)
        all_obs_c.append(extract_privfree_obs(env).detach().cpu())
        all_qcan.append(q_can.detach().cpu())
        all_tgt.append(tgt_indep.detach().cpu())

        prev = fin.clone()
        _, _, term, trunc, ex = env.step(act)
        if (term | trunc).any():
            for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                if not prev[eid]:
                    fin[eid] = True
                    passed[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                    ep_len[eid] = step + 1
        if fin.all():
            break

    pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    print(f"[0: latch16 ] {len(pids)}/{N} demos in {time.perf_counter()-t0:.1f}s | mean_len={ep_len[passed].float().mean():.1f}", flush=True)
    res = pack_episodes(all_rgb, all_obs_c, all_qcan, all_tgt, pids, ep_len, 0, stride_t=4, max_demos=140)
    renderer.close(); del env; torch.cuda.empty_cache()
    return res


def collect_ppo_expert(scene_name, task_id, ckpt_path, env_cls, stride_t, preview_step, preview_imgs):
    t0 = time.perf_counter()
    N = 192
    env = env_cls(scene_name, num_envs=N, seed=101 + task_id)
    renderer = MultiTaskEGLRenderer(env.solver.mj_model, scene_name, width=224, height=224)
    ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ckpt["model"])
    ac.eval()

    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    phys_p = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    all_rgb, all_obs_c, all_qcan, all_tgt = [], [], [], []

    for step in range(env.max_steps):
        with torch.no_grad():
            act = torch.clamp(ac.act_deterministic(obs), -1.0, 1.0)
        q_can = get_qcan_indep(env)
        tgt_indep = torch.clamp(q_can + act * env.act_scale, env.lo_all[env.indep_idx], env.hi_all[env.indep_idx])

        rgb_u8 = renderer.render_batch_torch(env.q_view, torch.device("cpu")) if (step % stride_t == 0) else None
        if step == preview_step and rgb_u8 is not None:
            preview_imgs[scene_name] = rgb_u8[0].permute(1, 2, 0).numpy()
        all_rgb.append(rgb_u8)
        all_obs_c.append(extract_privfree_obs(env).detach().cpu())
        all_qcan.append(q_can.detach().cpu())
        all_tgt.append(tgt_indep.detach().cpu())

        prev = fin.clone()
        obs, _, term, trunc, ex = env.step(act)
        if ex:
            for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                if not prev[eid]:
                    fin[eid] = True
                    passed[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                    phys_p[eid] = bool(ex["ep_phys_pass"][ki].item() > 0.5)
                    ep_len[eid] = step + 1
        if fin.all():
            break

    # Prefer strict phys_pass demos!
    pids = torch.nonzero(phys_p, as_tuple=False).squeeze(-1).tolist()
    if len(pids) < 120:
        pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    print(f"[{task_id}: {scene_name:8s}] {len(pids)}/{N} demos (phys_pass={int(phys_p.sum())}) in {time.perf_counter()-t0:.1f}s | mean_len={ep_len[passed].float().mean():.1f}", flush=True)
    res = pack_episodes(all_rgb, all_obs_c, all_qcan, all_tgt, pids, ep_len, task_id, stride_t=stride_t, max_demos=160)
    renderer.close(); del env; torch.cuda.empty_cache()
    return res


def collect_pebble07(preview_imgs):
    t0 = time.perf_counter()
    N = 256
    cand = json.loads(open(f"{_ROOT}/assets/rigid_pebble_1130/candidate.json").read())
    env = MineralV3Multi5GPUEnvV4("pebble07", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=104)
    renderer = MultiTaskEGLRenderer(env.solver.mj_model, "pebble07", width=224, height=224)

    q_base = env.init_q_single.clone()
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    B = np.zeros((3, 3), dtype=np.float64)
    p0 = env.bq_view[0, env.idx_tip, :3].cpu().numpy().copy()
    for axis in range(3):
        env.q_view[0] = q_base
        env.q_view[0, env.action_indices[axis]] += 0.01 * env.signs[axis]
        newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
        B[:, axis] = (env.bq_view[0, env.idx_tip, :3].cpu().numpy() - p0) / 0.01
    B_inv = np.linalg.inv(B)

    preshape = np.zeros(env.n_all_act, dtype=np.float32)
    for jn, jv in zip(cand["joint_names"], cand["joint_values"]):
        if jn in env.action_names:
            preshape[env.action_names.index(jn)] = jv
    env.q_view[0] = q_base
    env.q_view[0, env.action_indices] = torch.tensor(preshape, device="cuda:0") * env.signs
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    mid_pre = 0.5 * (env.bq_view[0, env.thumb_tip, :3] + env.bq_view[0, env.idx_tip, :3]).cpu().numpy()
    d_to_item = env.init_key_pos[0].cpu().numpy() - mid_pre

    w_above = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.028]))
    w_grasp = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.005]))
    w_lift  = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.055]))

    close_pose = preshape.copy()
    close_pose[env.action_names.index("digit_2_flex_1")] += 0.55
    close_pose[env.action_names.index("digit_2_flex_2")] += 0.75
    close_pose[env.action_names.index("digit_1_flex_1")] += 0.50
    close_pose[env.action_names.index("digit_1_flex_2")] += 0.50
    close_pose[env.action_names.index("arch_1")] += 0.15

    env.reset_all()
    indep_np = env.indep_idx.cpu().numpy()
    max_lift = torch.zeros(N, device="cuda:0")
    ep_len = torch.full((N,), 110, dtype=torch.int32, device="cuda:0")
    all_rgb, all_obs_c, all_qcan, all_tgt = [], [], [], []

    for step in range(110):
        tgt = preshape.copy()
        if step < 20:
            u = (step + 1) / 20.0
            tgt *= u
            tgt[:3] = w_above * u
        elif step < 40:
            u = (step - 19) / 20.0
            tgt[:3] = w_above + (w_grasp - w_above) * u
        elif step < 65:
            u = (step - 39) / 25.0
            tgt = preshape + (close_pose - preshape) * u
            tgt[:3] = w_grasp
        else:
            u = min(1.0, (step - 64) / 40.0)
            tgt = close_pose.copy()
            tgt[:3] = w_grasp + (w_lift - w_grasp) * u
        tgt_indep = torch.tensor(tgt[indep_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        rgb_u8 = renderer.render_batch_torch(env.q_view, torch.device("cpu")) if (step % 3 == 0) else None
        if step == 72 and rgb_u8 is not None:
            preview_imgs["pebble07"] = rgb_u8[0].permute(1, 2, 0).numpy()
        all_rgb.append(rgb_u8)
        all_obs_c.append(extract_privfree_obs(env).detach().cpu())
        all_qcan.append(q_can.detach().cpu())
        all_tgt.append(tgt_indep.detach().cpu())

        env.step(act)
        cur_lift = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
        max_lift = torch.maximum(max_lift, cur_lift)

    # Keep demos that cleanly lifted >= 12mm (official pebble grasp validation is >= 10mm!)
    passed = max_lift >= 12.0
    pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    print(f"[3: pebble07] {len(pids)}/{N} demos (lift>=12mm) in {time.perf_counter()-t0:.1f}s | mean_lift={max_lift[passed].mean() if pids else 0:.1f}mm", flush=True)
    res = pack_episodes(all_rgb, all_obs_c, all_qcan, all_tgt, pids, ep_len, 3, stride_t=3, max_demos=140)
    renderer.close(); del env; torch.cuda.empty_cache()
    return res


def main():
    preview_imgs = {}
    r0 = collect_latch16(preview_imgs)
    r1 = collect_ppo_expert("keys17",   1, f"{_DATA}/mineral_v3_rl_multi5/runs_v5/keys17/ckpt_best.pt",   MineralV3Multi5GPUEnvV4, stride_t=1, preview_step=12, preview_imgs=preview_imgs)
    r2 = collect_ppo_expert("handle13", 2, f"{_DATA}/mineral_v3_rl_multi5/runs_v3/handle13/ckpt_best.pt", MineralV3Multi5GPUEnv,   stride_t=2, preview_step=24, preview_imgs=preview_imgs)
    r3 = collect_pebble07(preview_imgs)

    # Save 4-task high-contrast RGB preview strip
    strip = Image.new("RGB", (224 * 4 + 12, 224 + 28), (24, 24, 28))
    draw = ImageDraw.Draw(strip)
    for k, tn in enumerate(TASK_NAMES):
        if tn in preview_imgs:
            strip.paste(Image.fromarray(preview_imgs[tn]), (k * 228, 24))
        draw.text((k * 228 + 6, 5), f"{k}: {tn}", fill=(245, 245, 245))
    strip.save(f"{_DATA}/mineral_v3_vla_4task/vla_4task_rgb_preview.png")

    # Merge all 4 tasks
    ds_rgb = torch.stack(r0[0] + r1[0] + r2[0] + r3[0], dim=0)
    ds_obs = torch.stack(r0[1] + r1[1] + r2[1] + r3[1], dim=0)
    ds_chunk = torch.stack(r0[2] + r1[2] + r2[2] + r3[2], dim=0)
    ds_tid = torch.tensor(r0[3] + r1[3] + r2[3] + r3[3], dtype=torch.long)

    obs_mean = ds_obs.mean(dim=0)
    obs_std = ds_obs.std(dim=0).clamp(min=0.05)

    out_path = Path(f"{_DATA}/mineral_v3_vla_4task/demos_4task_privfree.pt")
    torch.save(
        {
            "rgb": ds_rgb,
            "obs": ds_obs,
            "chunk": ds_chunk,
            "task_id": ds_tid,
            "task_names": TASK_NAMES,
            "task_prompts": TASK_PROMPTS,
            "chunk_scale": CHUNK_SCALE,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "chunk_size": H,
            "hist_k": HIST_K,
            "hist_stride": HIST_STRIDE,
            "obs_c_dim": OBS_C_DIM,
        },
        out_path,
    )
    counts = [(ds_tid == i).sum().item() for i in range(4)]
    cmax = {TASK_NAMES[i]: round(float(ds_chunk[ds_tid == i].abs().max().item()), 2) for i in range(4)}
    print(f"[CHUNK MAX] {cmax}", flush=True)
    print(f"[SAVED 4-TASK DATASET] {out_path} | total M={len(ds_rgb)} | per-task samples={dict(zip(TASK_NAMES, counts))} | obs_dim={ds_obs.shape[1]} (ZERO privileged object GT!)", flush=True)


if __name__ == "__main__":
    main()

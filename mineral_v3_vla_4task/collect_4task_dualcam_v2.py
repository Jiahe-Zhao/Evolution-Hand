"""Collect Dual-Camera V2 (Unified Head + Palmar Wrist) privilege-free 4-task dataset.
Upgrades over V1:
  - latch16: 2x denser sampling (stride_t=2 instead of 4, max_demos=160)
  - pebble07: tuned low-penetration opposing pinch (d2a=+0.12, a1=-0.15, d3..5=-0.25, z=0.015, sc=0.55),
              sorted by lowest (pen_mm + 0.2 * self_n), max_demos=150
"""
import os
os.environ["MUJOCO_GL"] = "egl"

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/home/zjh/mineral_v3_rl_latch16")
sys.path.insert(0, "/home/zjh/mineral_v3_rl_multi5")
sys.path.insert(0, "/home/zjh/mineral_v3_vla_rft")
sys.path.insert(0, "/home/zjh/mineral_v3_vla_4task")

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from env_multi5_gpu import MineralV3Multi5GPUEnv
from env_multi5_gpu_v4 import MineralV3Multi5GPUEnv as MineralV3Multi5GPUEnvV4
from train_ppo_multi5 import ActorCritic
from dual_cam_render import DualCamEGLRenderer
from collect_natural_demos import build_natural_waypoints, eval_natural_target
from collect_4task_demos import (
    TASK_PROMPTS, TASK_NAMES, HIST_K, HIST_STRIDE, H, OBS_C_DIM, CHUNK_SCALE,
    extract_privfree_obs, get_qcan_indep,
)
import newton


def pack_dual(all_head, all_wrist, all_obs_c, all_qcan, all_tgt, pass_ids, ep_len, task_id, stride_t, max_demos=150):
    ds_h, ds_w, ds_obs, ds_chunk, ds_tid = [], [], [], [], []
    for eid in pass_ids[:max_demos]:
        L = int(ep_len[eid].item())
        for t in range(0, L, stride_t):
            if all_head[t] is None:
                continue
            hist = [all_obs_c[max(0, t - i * HIST_STRIDE)][eid] for i in reversed(range(HIST_K))]
            q_anchor = all_qcan[t][eid]
            chunk = [torch.clamp((all_tgt[min(t + k, L - 1)][eid] - q_anchor) / CHUNK_SCALE, -3.0, 3.0) for k in range(H)]
            ds_h.append(all_head[t][eid])
            ds_w.append(all_wrist[t][eid])
            ds_obs.append(torch.cat(hist, dim=-1))
            ds_chunk.append(torch.stack(chunk, dim=0))
            ds_tid.append(task_id)
    return ds_h, ds_w, ds_obs, ds_chunk, ds_tid


def collect_latch16():
    t0 = time.perf_counter()
    N = 192
    stride_t = 2
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=220,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=201,
    )
    ren = DualCamEGLRenderer(env.solver.mj_model, "latch16", width=224, height=224)
    init_tip = env.init_tip.cpu().numpy().astype(np.float64)
    B_inv_np = env.B_inv.cpu().numpy().astype(np.float64)
    pts = build_natural_waypoints(init_tip)
    indep_np = env.indep_idx.cpu().numpy()

    env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(210):
        tgt_all = eval_natural_target(step * 0.02, pts, init_tip, B_inv_np, env.action_names)
        tgt_indep = torch.tensor(tgt_all[indep_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        if step % stride_t == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device("cpu"))
        else:
            hu, wu = None, None
        all_h.append(hu); all_w.append(wu)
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
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, 0, stride_t=stride_t, max_demos=160)
    print(f"[DUAL V2 0: latch16 ] {len(pids)}/{N} demos -> {len(res[0])} samples (stride={stride_t}) in {time.perf_counter()-t0:.1f}s", flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_ppo(scene_name, task_id, ckpt_path, env_cls, stride_t):
    t0 = time.perf_counter()
    N = 192
    env = env_cls(scene_name, num_envs=N, seed=201 + task_id)
    ren = DualCamEGLRenderer(env.solver.mj_model, scene_name, width=224, height=224)
    ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ckpt["model"])
    ac.eval()

    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    phys_p = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(env.max_steps):
        with torch.no_grad():
            act = torch.clamp(ac.act_deterministic(obs), -1.0, 1.0)
        q_can = get_qcan_indep(env)
        tgt_indep = torch.clamp(q_can + act * env.act_scale, env.lo_all[env.indep_idx], env.hi_all[env.indep_idx])
        if step % stride_t == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device("cpu"))
        else:
            hu, wu = None, None
        all_h.append(hu); all_w.append(wu)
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

    pids = torch.nonzero(phys_p, as_tuple=False).squeeze(-1).tolist()
    if len(pids) < 120:
        pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, task_id, stride_t=stride_t, max_demos=150)
    print(f"[DUAL V2 {task_id}: {scene_name:8s}] {len(pids)}/{N} demos (phys={int(phys_p.sum())}) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s", flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_pebble07():
    t0 = time.perf_counter()
    N = 256
    stride_t = 2
    cand = json.loads(open("/home/zjh/ax50_hand_vnext_20261205/assets/rigid_pebble_1130/candidate.json").read())
    env = MineralV3Multi5GPUEnvV4("pebble07", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=204)
    ren = DualCamEGLRenderer(env.solver.mj_model, "pebble07", width=224, height=224)

    q_base = env.init_q_single.clone()
    env.q_view[0] = q_base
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
    # V2 collision-reduced preshape: abduct index slightly, relax arch_1, splay digits 3-5
    preshape[env.action_names.index("digit_2_abduct")] += 0.12
    preshape[env.action_names.index("arch_1")] -= 0.15
    for jn in ["digit_3_flex_1", "digit_4_flex_1", "digit_5_flex_1"]:
        preshape[env.action_names.index(jn)] = -0.25

    env.q_view[0] = q_base
    env.q_view[0, env.action_indices] = torch.tensor(preshape, device="cuda:0") * env.signs
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    mid_pre = 0.5 * (env.bq_view[0, env.thumb_tip, :3] + env.bq_view[0, env.idx_tip, :3]).cpu().numpy()
    d_to_item = env.init_key_pos[0].cpu().numpy() - mid_pre

    w_above = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.030]))
    w_grasp = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.015]))
    w_lift  = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.055]))

    p_above = preshape.copy(); p_above[:3] += w_above
    p_grasp = preshape.copy(); p_grasp[:3] += w_grasp
    p_close = p_grasp.copy()
    for jn, dv in [("digit_2_flex_1", 0.32), ("digit_2_flex_2", 0.42), ("digit_1_flex_1", 0.28), ("digit_1_flex_2", 0.28)]:
        p_close[env.action_names.index(jn)] += dv
    p_lift = p_close.copy(); p_lift[:3] = preshape[:3] + w_lift

    env.reset_all()
    indep_np = env.indep_idx.cpu().numpy()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    ep_pen = torch.full((N,), 999.0, device="cuda:0")
    ep_self = torch.full((N,), 999.0, device="cuda:0")
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(env.max_steps):
        if step < 20:
            a = step / 20.0; tgt = (1 - a) * preshape + a * p_above
        elif step < 40:
            a = (step - 20) / 20.0; tgt = (1 - a) * p_above + a * p_grasp
        elif step < 62:
            a = (step - 40) / 22.0; tgt = (1 - a) * p_grasp + a * p_close
        else:
            a = min(1.0, (step - 62) / 22.0); tgt = (1 - a) * p_close + a * p_lift

        tgt_indep = torch.tensor(tgt[indep_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        if step % stride_t == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device("cpu"))
        else:
            hu, wu = None, None
        all_h.append(hu); all_w.append(wu)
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
                    ep_pen[eid] = ex["ep_max_pen_mm"][ki]
                    ep_self[eid] = ex["ep_max_self_n"][ki]
        if fin.all():
            break

    pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    # Sort by cleanest physical quality
    pids.sort(key=lambda eid: float(ep_pen[eid].item() + 0.2 * ep_self[eid].item()))
    kept = pids[:150]
    mean_pen = float(ep_pen[kept].mean().item()) if kept else 0.0
    mean_self = float(ep_self[kept].mean().item()) if kept else 0.0
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, kept, ep_len, 3, stride_t=stride_t, max_demos=150)
    print(f"[DUAL V2 3: pebble07] {len(pids)}/{N} ok (kept {len(kept)}, pen={mean_pen:.2f}mm, self={mean_self:.2f}N) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s", flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def main():
    out_path = Path("/home/zjh/mineral_v3_vla_4task/demos_4task_dualcam_v2.pt")
    parts = [
        collect_latch16(),
        collect_ppo("keys17", 1, "/home/zjh/mineral_v3_rl_multi5/runs_v5/keys17/ckpt_best.pt", MineralV3Multi5GPUEnvV4, stride_t=1),
        collect_ppo("handle13", 2, "/home/zjh/mineral_v3_rl_multi5/runs_v3/handle13/ckpt_best.pt", MineralV3Multi5GPUEnv, stride_t=2),
        collect_pebble07(),
    ]
    head = torch.stack(sum((p[0] for p in parts), []), dim=0)
    wrist = torch.stack(sum((p[1] for p in parts), []), dim=0)
    obs = torch.stack(sum((p[2] for p in parts), []), dim=0)
    chunk = torch.stack(sum((p[3] for p in parts), []), dim=0)
    tid = torch.tensor(sum((p[4] for p in parts), []), dtype=torch.long)

    obs_mean = obs.mean(dim=0)
    obs_std = obs.std(dim=0).clamp(min=0.05)

    torch.save({
        "head_u8": head,
        "wrist_u8": wrist,
        "obs": obs,
        "chunk": chunk,
        "task_id": tid,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "task_names": TASK_NAMES,
        "task_prompts": TASK_PROMPTS,
        "H": H,
        "chunk_scale": CHUNK_SCALE,
    }, out_path)
    counts = {TASK_NAMES[i]: int((tid == i).sum().item()) for i in range(4)}
    print(f"[SAVED V2] {out_path} | total={len(tid)} | per_task={counts} | size={out_path.stat().st_size/1e9:.2f}GB", flush=True)


if __name__ == "__main__":
    main()

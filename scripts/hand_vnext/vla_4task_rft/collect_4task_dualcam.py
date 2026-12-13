"""Collect Dual-Camera (Unified Head + Palmar Wrist) privilege-free 4-task dataset."""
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

sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_multi5")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_rft")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_4task")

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
    N = 160
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=220,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=101,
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

        if step % 4 == 0:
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
    print(f"[DUAL 0: latch16 ] {len(pids)}/{N} demos in {time.perf_counter()-t0:.1f}s", flush=True)
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, 0, stride_t=4, max_demos=140)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_ppo(scene_name, task_id, ckpt_path, env_cls, stride_t):
    t0 = time.perf_counter()
    N = 192
    env = env_cls(scene_name, num_envs=N, seed=101 + task_id)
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
    print(f"[DUAL {task_id}: {scene_name:8s}] {len(pids)}/{N} demos (phys_pass={int(phys_p.sum())}) in {time.perf_counter()-t0:.1f}s", flush=True)
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, task_id, stride_t=stride_t, max_demos=150)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_pebble07():
    t0 = time.perf_counter()
    N = 256
    cand = json.loads(open(f"{_ROOT}/assets/rigid_pebble_1130/candidate.json").read())
    env = MineralV3Multi5GPUEnvV4("pebble07", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=104)
    ren = DualCamEGLRenderer(env.solver.mj_model, "pebble07", width=224, height=224)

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
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(110):
        tgt = preshape.copy()
        if step < 20:
            u = (step + 1) / 20.0
            tgt *= u; tgt[:3] = w_above * u
        elif step < 40:
            u = (step - 19) / 20.0
            tgt[:3] = w_above + (w_grasp - w_above) * u
        elif step < 65:
            u = (step - 39) / 25.0
            tgt = preshape + (close_pose - preshape) * u; tgt[:3] = w_grasp
        else:
            u = min(1.0, (step - 64) / 40.0)
            tgt = close_pose.copy(); tgt[:3] = w_grasp + (w_lift - w_grasp) * u
        tgt_indep = torch.tensor(tgt[indep_np], dtype=torch.float32, device="cuda:0").unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)
        if step % 3 == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device("cpu"))
        else:
            hu, wu = None, None
        all_h.append(hu); all_w.append(wu)
        all_obs_c.append(extract_privfree_obs(env).detach().cpu())
        all_qcan.append(q_can.detach().cpu())
        all_tgt.append(tgt_indep.detach().cpu())

        env.step(act)
        cur_lift = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
        max_lift = torch.maximum(max_lift, cur_lift)

    passed = max_lift >= 12.0
    pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    print(f"[DUAL 3: pebble07] {len(pids)}/{N} demos (lift>=12mm) in {time.perf_counter()-t0:.1f}s", flush=True)
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, 3, stride_t=3, max_demos=140)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def main():
    r0 = collect_latch16()
    r1 = collect_ppo("keys17",   1, f"{_DATA}/mineral_v3_rl_multi5/runs_v5/keys17/ckpt_best.pt",   MineralV3Multi5GPUEnvV4, stride_t=1)
    r2 = collect_ppo("handle13", 2, f"{_DATA}/mineral_v3_rl_multi5/runs_v3/handle13/ckpt_best.pt", MineralV3Multi5GPUEnv,   stride_t=2)
    r3 = collect_pebble07()

    ds_h = torch.stack(r0[0] + r1[0] + r2[0] + r3[0], dim=0)
    ds_w = torch.stack(r0[1] + r1[1] + r2[1] + r3[1], dim=0)
    ds_obs = torch.stack(r0[2] + r1[2] + r2[2] + r3[2], dim=0)
    ds_chunk = torch.stack(r0[3] + r1[3] + r2[3] + r3[3], dim=0)
    ds_tid = torch.tensor(r0[4] + r1[4] + r2[4] + r3[4], dtype=torch.long)

    obs_mean = ds_obs.mean(dim=0)
    obs_std = ds_obs.std(dim=0).clamp(min=0.05)

    out_path = Path(f"{_DATA}/mineral_v3_vla_4task/demos_4task_dualcam.pt")
    torch.save({
        "head_rgb": ds_h, "wrist_rgb": ds_w, "obs": ds_obs, "chunk": ds_chunk, "task_id": ds_tid,
        "task_names": TASK_NAMES, "task_prompts": TASK_PROMPTS, "chunk_scale": CHUNK_SCALE,
        "obs_mean": obs_mean, "obs_std": obs_std, "chunk_size": H, "hist_k": HIST_K,
        "hist_stride": HIST_STRIDE, "obs_c_dim": OBS_C_DIM,
    }, out_path)
    counts = [(ds_tid == i).sum().item() for i in range(4)]
    print(f"[SAVED DUAL-CAM DATASET] {out_path} | M={len(ds_h)} | per-task={dict(zip(TASK_NAMES, counts))} | head={tuple(ds_h.shape)} wrist={tuple(ds_w.shape)}", flush=True)


if __name__ == "__main__":
    main()

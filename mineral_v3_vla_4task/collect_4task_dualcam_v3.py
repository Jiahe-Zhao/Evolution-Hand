"""Collect Dual-Camera V3 privilege-free 4-task dataset under P0-Verified physics (p0_physics=True).
Upgrades over V2:
  - All 4 envs run with verified P0 physics (solref=[0.008,1.0], damp=0.03, arm=5e-4, iter=20, impratio=5.0, proximal excludes)
  - pebble07: sc=0.35 gentle opposing pinch -> 100% STRICT PASS (pen ~0.66mm, self ~0.14N), stride_t=2, max_demos=150
  - latch16 : stride_t=2, max_demos=160
  - keys17 / handle13 : 100% / 97% STRICT PASS PPO experts under P0 physics
"""
import os
os.environ['MUJOCO_GL'] = 'egl'

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/home/zjh/mineral_v3_rl_latch16')
sys.path.insert(0, '/home/zjh/mineral_v3_rl_multi5')
sys.path.insert(0, '/home/zjh/mineral_v3_vla_rft')
sys.path.insert(0, '/home/zjh/mineral_v3_vla_4task')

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
from collect_4task_dualcam_v2 import pack_dual
import newton


def collect_latch16():
    t0 = time.perf_counter()
    N = 192
    stride_t = 2
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side='left', sim_dt=0.001, substeps=20, max_steps=220,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=301,
    )
    ren = DualCamEGLRenderer(env.solver.mj_model, 'latch16', width=224, height=224)
    init_tip = env.init_tip.cpu().numpy().astype(np.float64)
    B_inv_np = env.B_inv.cpu().numpy().astype(np.float64)
    pts = build_natural_waypoints(init_tip)
    indep_np = env.indep_idx.cpu().numpy()

    env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    passed = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    ep_len = torch.zeros(N, dtype=torch.int32, device='cuda:0')
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(210):
        tgt_all = eval_natural_target(step * 0.02, pts, init_tip, B_inv_np, env.action_names)
        tgt_indep = torch.tensor(tgt_all[indep_np], dtype=torch.float32, device='cuda:0').unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)

        if step % stride_t == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device('cpu'))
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
                    passed[eid] = bool(ex['ep_success'][ki].item() > 0.5)
                    ep_len[eid] = step + 1
        if fin.all():
            break

    pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, 0, stride_t=stride_t, max_demos=160)
    print(f'[DUAL V3 0: latch16 ] {len(pids)}/{N} demos -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s', flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_ppo(scene_name, task_id, ckpt_path, env_cls, stride_t):
    t0 = time.perf_counter()
    N = 192
    env = env_cls(scene_name, num_envs=N, seed=301 + task_id)
    ren = DualCamEGLRenderer(env.solver.mj_model, scene_name, width=224, height=224)
    ckpt = torch.load(ckpt_path, map_location='cuda:0', weights_only=False)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ckpt['model'])
    ac.eval()

    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    passed = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    phys_p = torch.zeros(N, dtype=torch.bool, device='cuda:0')
    ep_len = torch.zeros(N, dtype=torch.int32, device='cuda:0')
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(env.max_steps):
        with torch.no_grad():
            act = torch.clamp(ac.act_deterministic(obs), -1.0, 1.0)
        q_can = get_qcan_indep(env)
        tgt_indep = torch.clamp(q_can + act * env.act_scale, env.lo_all[env.indep_idx], env.hi_all[env.indep_idx])
        if step % stride_t == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device('cpu'))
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
                    passed[eid] = bool(ex['ep_success'][ki].item() > 0.5)
                    phys_p[eid] = bool(ex['ep_phys_pass'][ki].item() > 0.5)
                    ep_len[eid] = step + 1
        if fin.all():
            break

    pids = torch.nonzero(phys_p, as_tuple=False).squeeze(-1).tolist()
    if len(pids) < 120:
        pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, task_id, stride_t=stride_t, max_demos=150)
    print(f'[DUAL V3 {task_id}: {scene_name:8s}] {len(pids)}/{N} demos (phys={int(phys_p.sum())}) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s', flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_pebble07():
    t0 = time.perf_counter()
    N = 192
    stride_t = 2
    cand = json.loads(open('/home/zjh/ax50_hand_vnext_20261205/assets/rigid_pebble_1130/candidate.json').read())
    env = MineralV3Multi5GPUEnvV4('pebble07', num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=304)
    ren = DualCamEGLRenderer(env.solver.mj_model, 'pebble07', width=224, height=224)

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
    for jn, jv in zip(cand['joint_names'], cand['joint_values']):
        if jn in env.action_names:
            preshape[env.action_names.index(jn)] = jv
    env.q_view[0] = q_base
    env.q_view[0, env.action_indices] = torch.tensor(preshape, device='cuda:0') * env.signs
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    mid_pre = 0.5 * (env.bq_view[0, env.thumb_tip, :3] + env.bq_view[0, env.idx_tip, :3]).cpu().numpy()
    d_to_item = env.init_key_pos[0].cpu().numpy() - mid_pre

    w_above = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.028]))
    w_grasp = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.015]))
    w_lift  = B_inv @ (d_to_item + np.array([0.0, 0.0, 0.055]))

    sc = 0.35
    close_pose = preshape.copy()
    for jn, dv in [('digit_2_flex_1', 0.55), ('digit_2_flex_2', 0.75), ('digit_1_flex_1', 0.50), ('digit_1_flex_2', 0.50), ('arch_1', 0.15)]:
        close_pose[env.action_names.index(jn)] += dv * sc

    env.reset_all()
    indep_np = env.indep_idx.cpu().numpy()
    max_lift = torch.zeros(N, device='cuda:0')
    ep_len = torch.full((N,), 110, dtype=torch.int32, device='cuda:0')
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(110):
        tgt = preshape.copy()
        if step < 20:
            u = (step + 1) / 20.0; tgt *= u; tgt[:3] = w_above * u
        elif step < 40:
            u = (step - 19) / 20.0; tgt[:3] = w_above + (w_grasp - w_above) * u
        elif step < 65:
            u = (step - 39) / 25.0; tgt = preshape + (close_pose - preshape) * u; tgt[:3] = w_grasp
        else:
            u = min(1.0, (step - 64) / 40.0); tgt = close_pose.copy(); tgt[:3] = w_grasp + (w_lift - w_grasp) * u
        tgt_indep = torch.tensor(tgt[indep_np], dtype=torch.float32, device='cuda:0').unsqueeze(0).expand(N, -1)
        q_can = get_qcan_indep(env)
        act = torch.clamp((tgt_indep - q_can) / env.act_scale, -1.0, 1.0)
        if step % stride_t == 0:
            hu, wu = ren.render_batch_torch(env.q_view, torch.device('cpu'))
        else:
            hu, wu = None, None
        all_h.append(hu); all_w.append(wu)
        all_obs_c.append(extract_privfree_obs(env).detach().cpu())
        all_qcan.append(q_can.detach().cpu())
        all_tgt.append(tgt_indep.detach().cpu())
        env.step(act)
        max_lift = torch.maximum(max_lift, (env.bq_view[:, env.body_ids['item'], 2] - env.init_key_pos[0, 2]) * 1000.0)

    sr = max_lift >= 12.0
    pp = sr & (env.ep_max_pen_mm < 0.80) & (env.ep_max_self_n < 1.00)
    pids = torch.nonzero(pp, as_tuple=False).squeeze(-1).tolist()
    if len(pids) < 120:
        pids = torch.nonzero(sr, as_tuple=False).squeeze(-1).tolist()
    kept = pids[:150]
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, kept, ep_len, 3, stride_t=stride_t, max_demos=150)
    print(f'[DUAL V3 3: pebble07] {int(sr.sum())}/{N} SR, {int(pp.sum())}/{N} STRICT PASS (pen={env.ep_max_pen_mm[kept].mean():.2f}mm, self={env.ep_max_self_n[kept].mean():.2f}N) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s', flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def main():
    out_path = Path('/home/zjh/mineral_v3_vla_4task/demos_4task_dualcam_v3.pt')
    parts = [
        collect_latch16(),
        collect_ppo('keys17', 1, '/home/zjh/mineral_v3_rl_multi5/runs_v5/keys17/ckpt_best.pt', MineralV3Multi5GPUEnvV4, stride_t=1),
        collect_ppo('handle13', 2, '/home/zjh/mineral_v3_rl_multi5/runs_v3/handle13/ckpt_best.pt', MineralV3Multi5GPUEnv, stride_t=2),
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
        'head_u8': head, 'wrist_u8': wrist, 'obs': obs, 'chunk': chunk, 'task_id': tid,
        'obs_mean': obs_mean, 'obs_std': obs_std,
        'task_names': TASK_NAMES, 'task_prompts': TASK_PROMPTS, 'H': H, 'chunk_scale': CHUNK_SCALE,
    }, out_path)
    counts = {TASK_NAMES[i]: int((tid == i).sum().item()) for i in range(4)}
    print(f'[SAVED V3] {out_path} | total={len(tid)} | per_task={counts} | size={out_path.stat().st_size/1e9:.2f}GB', flush=True)


if __name__ == '__main__':
    main()

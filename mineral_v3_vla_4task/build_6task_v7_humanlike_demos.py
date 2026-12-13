"""Build 6-Task Humanlike Dual-Camera V7 dataset:
  - tid=0 (latch16): Expanded HL-V1 demos (N=384, up to 260 clean demos)
  - tid=1 (keys17), tid=2 (handle13 HL-V2), tid=3 (pebble07): Clean demos reused from V6
  - tid=4 (fruit02): NEW 100.0% STRICT PASS stem+gravity opposing-pinch demos (N=256, 180 demos, pen=0.67mm)
  - tid=5 (nut15):   Expanded clean P0 demos (N=512, up to 320 demos -> ~3x more nut15 frames!)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ["MUJOCO_GL"] = "egl"
import sys, time
import torch


from env_latch16_humanlike import MineralV3Latch16GPUEnvV2 as HumanlikeLatch16Env
from env_humanlike_gpu import MineralV3Multi5GPUEnv as HumanlikeMultiEnv
from env_multi9_gpu import MineralV3Multi5GPUEnv as MineralV3Multi9GPUEnv
from train_ppo_multi9_p0 import ActorCritic
from train_ppo_gpu_v2 import ActorCritic as LatchAC, RunningMeanStdGPU
from dual_cam_render import DualCamEGLRenderer
from collect_4task_demos import H, CHUNK_SCALE, extract_privfree_obs, get_qcan_indep
from collect_4task_dualcam_v2 import pack_dual
from fruit02_pinch_demo import build_fruit02_pinch_plan, fruit02_demo_action

out_path = _DATA / "mineral_v3_vla_4task/demos_6task_dualcam_v7_humanlike.pt"
if out_path.exists():
    raise FileExistsError(f"Preserving dataset: {out_path}")

TASK_NAMES_6 = ["latch16", "keys17", "handle13", "pebble07", "fruit02", "nut15"]
TASK_PROMPTS_6 = [
    "Slide the latch open and lift the lid.",
    "Press all four spring keys down.",
    "Grasp the hinged handle and lift the container.",
    "Pinch the target pebble gently and lift it.",
    "Grasp the fruit cleanly and lift it up.",
    "Rotate the nut clockwise along the threaded stud.",
]


def collect_latch16_hl(N=384, stride_t=1, max_demos=260):
    t0 = time.perf_counter()
    env = HumanlikeLatch16Env(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=120,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=701,
    )
    ren = DualCamEGLRenderer(env.solver.mj_model, "latch16", width=224, height=224)
    ckpt = torch.load(f"{_DATA}/mineral_v3_rl_latch16/runs_humanlike/latch16/ckpt_iter0500.pt", map_location="cuda:0", weights_only=False)
    ac = LatchAC(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ckpt["model"]); ac.eval()
    obs_rms = RunningMeanStdGPU((env.obs_dim,), torch.device("cuda:0"))
    obs_rms.mean = ckpt["obs_rms"]["mean"].to("cuda:0")
    obs_rms.var = ckpt["obs_rms"]["var"].to("cuda:0")
    obs_rms.count = ckpt["obs_rms"]["count"].to("cuda:0")

    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    phys_p = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    ep_pen = torch.full((N,), 999.0, device="cuda:0")
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(env.max_steps):
        with torch.no_grad():
            act = torch.clamp(ac.actor(obs_rms.normalize(obs)), -1.0, 1.0)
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
                    ep_pen[eid] = ex["ep_max_pen_mm"][ki]
                    ep_len[eid] = step + 1
        if fin.all():
            break

    sr_ids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    sr_ids.sort(key=lambda eid: (0 if phys_p[eid] else 1, float(ep_pen[eid].item())))
    kept = sr_ids[:max_demos]
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, kept, ep_len, 0, stride_t=stride_t, max_demos=max_demos)
    m_pen = float(ep_pen[kept].mean().item()) if kept else 0.0
    m_len = float(ep_len[kept].float().mean().item()) if kept else 0.0
    print(f"[DUAL V7 0: latch16 ] {len(sr_ids)}/{N} SR, {int(phys_p.sum())}/{N} PASS (kept {len(kept)}, pen={m_pen:.2f}mm, len={m_len:.1f}) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s", flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_fruit02_stem(N=256, stride_t=3, max_demos=180):
    t0 = time.perf_counter()
    env = HumanlikeMultiEnv("fruit02", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=704)
    plan = build_fruit02_pinch_plan(env)
    ren = DualCamEGLRenderer(env.solver.mj_model, "fruit02", width=224, height=224)

    env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    phys_p = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    ep_pen = torch.full((N,), 999.0, device="cuda:0")
    all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

    for step in range(150):
        act = fruit02_demo_action(env, plan, step)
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
        _, _, term, trunc, ex = env.step(act)
        if ex:
            for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                if not prev[eid]:
                    fin[eid] = True
                    passed[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                    phys_p[eid] = bool(ex["ep_phys_pass"][ki].item() > 0.5)
                    ep_pen[eid] = ex["ep_max_pen_mm"][ki]
                    ep_len[eid] = step + 1
        if fin.all():
            break

    sr_ids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    sr_ids.sort(key=lambda eid: (0 if phys_p[eid] else 1, float(ep_pen[eid].item())))
    kept = sr_ids[:max_demos]
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, kept, ep_len, 4, stride_t=stride_t, max_demos=max_demos)
    m_pen = float(ep_pen[kept].mean().item()) if kept else 0.0
    m_len = float(ep_len[kept].float().mean().item()) if kept else 0.0
    print(f"[DUAL V7 4: fruit02 ] {len(sr_ids)}/{N} SR, {int(phys_p.sum())}/{N} PASS (kept {len(kept)}, pen={m_pen:.2f}mm, len={m_len:.1f}) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s", flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


def collect_nut15_expanded(N=512, stride_t=1, max_demos=320):
    t0 = time.perf_counter()
    env = MineralV3Multi9GPUEnv("nut15", num_envs=N, seed=705)
    ren = DualCamEGLRenderer(env.solver.mj_model, "nut15", width=224, height=224)
    ck = torch.load(f"{_DATA}/mineral_v3_rl_multi5/runs_p0_2stage/nut15_s2/ckpt_best.pt", map_location="cuda:0", weights_only=False)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ck["model"]); ac.eval()

    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    passed = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    phys_p = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    ep_len = torch.zeros(N, dtype=torch.int32, device="cuda:0")
    ep_pen = torch.full((N,), 999.0, device="cuda:0")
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
                    ep_pen[eid] = ex["ep_max_pen_mm"][ki]
                    ep_len[eid] = step + 1
        if fin.all():
            break

    sr_ids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    sr_ids.sort(key=lambda eid: (0 if phys_p[eid] else 1, float(ep_pen[eid].item())))
    kept = sr_ids[:max_demos]
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, kept, ep_len, 5, stride_t=stride_t, max_demos=max_demos)
    m_pen = float(ep_pen[kept].mean().item()) if kept else 0.0
    m_len = float(ep_len[kept].float().mean().item()) if kept else 0.0
    print(f"[DUAL V7 5: nut15   ] {len(sr_ids)}/{N} SR, {int(phys_p.sum())}/{N} PASS (kept {len(kept)}, pen={m_pen:.2f}mm, len={m_len:.1f}) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s", flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


p0 = collect_latch16_hl(N=384, stride_t=1, max_demos=260)
p4 = collect_fruit02_stem(N=256, stride_t=3, max_demos=180)
p5 = collect_nut15_expanded(N=512, stride_t=1, max_demos=320)

v6 = torch.load(f"{_DATA}/mineral_v3_vla_4task/demos_6task_dualcam_v6_humanlike.pt", map_location="cpu", weights_only=False)
keep_mask = (v6["task_id"] == 1) | (v6["task_id"] == 2) | (v6["task_id"] == 3)

head  = torch.cat([v6["head_u8"][keep_mask],  torch.stack(p0[0] + p4[0] + p5[0], dim=0)], dim=0)
wrist = torch.cat([v6["wrist_u8"][keep_mask], torch.stack(p0[1] + p4[1] + p5[1], dim=0)], dim=0)
obs   = torch.cat([v6["obs"][keep_mask],      torch.stack(p0[2] + p4[2] + p5[2], dim=0)], dim=0)
chunk = torch.cat([v6["chunk"][keep_mask],    torch.stack(p0[3] + p4[3] + p5[3], dim=0)], dim=0)
tid   = torch.cat([v6["task_id"][keep_mask],  torch.tensor(p0[4] + p4[4] + p5[4], dtype=torch.long)], dim=0)

obs_mean = obs.mean(dim=0)
obs_std  = obs.std(dim=0).clamp(min=0.05)

torch.save({
    "head_u8": head, "wrist_u8": wrist, "obs": obs, "chunk": chunk, "task_id": tid,
    "obs_mean": obs_mean, "obs_std": obs_std,
    "task_names": TASK_NAMES_6, "task_prompts": TASK_PROMPTS_6, "H": H, "chunk_scale": CHUNK_SCALE,
}, out_path)
counts = {TASK_NAMES_6[i]: int((tid == i).sum().item()) for i in range(6)}
print(f"[SAVED V7 HUMANLIKE 6-TASK] {out_path} | total={len(tid)} | per_task={counts} | size={out_path.stat().st_size/1e9:.2f}GB", flush=True)

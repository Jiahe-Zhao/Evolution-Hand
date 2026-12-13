"""Build 6-Task Unified Dual-Camera V5 dataset by appending fruit02 (tid=4) & nut15 (tid=5)
P0-PPO experts to demos_4task_dualcam_v4.pt."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ['MUJOCO_GL'] = 'egl'
import sys, time
import torch


from env_multi9_gpu import MineralV3Multi5GPUEnv
from train_ppo_multi9_p0 import ActorCritic
from dual_cam_render import DualCamEGLRenderer
from collect_4task_demos import H, CHUNK_SCALE, extract_privfree_obs, get_qcan_indep
from collect_4task_dualcam_v2 import pack_dual

TASK_NAMES_6 = ['latch16', 'keys17', 'handle13', 'pebble07', 'fruit02', 'nut15']
TASK_PROMPTS_6 = [
    'Slide the latch open and lift the lid.',
    'Press all four spring keys down.',
    'Grasp the hinged handle and lift the container.',
    'Pinch the target pebble gently and lift it.',
    'Grasp the fruit cleanly and lift it up.',
    'Rotate the nut clockwise along the threaded stud.',
]


def collect_new_ppo(scene_name, task_id, ckpt_path, N, stride_t, max_demos=150):
    t0 = time.perf_counter()
    env = MineralV3Multi5GPUEnv(scene_name, num_envs=N, seed=501 + task_id)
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
    ep_pen = torch.full((N,), 999.0, device='cuda:0')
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
                    ep_pen[eid] = ex['ep_max_pen_mm'][ki]
                    ep_len[eid] = step + 1
        if fin.all():
            break

    # Prefer phys_pass first, then cleanest SR sorted by lowest pen
    sr_ids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
    sr_ids.sort(key=lambda eid: (0 if phys_p[eid] else 1, float(ep_pen[eid].item())))
    kept = sr_ids[:max_demos]
    res = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, kept, ep_len, task_id, stride_t=stride_t, max_demos=max_demos)
    m_pen = float(ep_pen[kept].mean().item()) if kept else 0.0
    m_len = float(ep_len[kept].float().mean().item()) if kept else 0.0
    print(f'[DUAL V5 {task_id}: {scene_name:8s}] {len(sr_ids)}/{N} SR, {int(phys_p.sum())}/{N} PASS (kept {len(kept)}, pen={m_pen:.2f}mm, len={m_len:.1f}) -> {len(res[0])} samples in {time.perf_counter()-t0:.1f}s', flush=True)
    ren.close(); del env; torch.cuda.empty_cache()
    return res


p4 = collect_new_ppo('fruit02', 4, f'{_DATA}/mineral_v3_rl_multi5/runs_p0_2stage/fruit02_s3/ckpt_best.pt', N=192, stride_t=1, max_demos=150)
p5 = collect_new_ppo('nut15',   5, f'{_DATA}/mineral_v3_rl_multi5/runs_p0_2stage/nut15_s2/ckpt_best.pt',   N=256, stride_t=2, max_demos=150)

v4 = torch.load(f'{_DATA}/mineral_v3_vla_4task/demos_4task_dualcam_v4.pt', map_location='cpu', weights_only=False)
head = torch.cat([v4['head_u8'], torch.stack(p4[0] + p5[0], dim=0)], dim=0)
wrist = torch.cat([v4['wrist_u8'], torch.stack(p4[1] + p5[1], dim=0)], dim=0)
obs = torch.cat([v4['obs'], torch.stack(p4[2] + p5[2], dim=0)], dim=0)
chunk = torch.cat([v4['chunk'], torch.stack(p4[3] + p5[3], dim=0)], dim=0)
tid = torch.cat([v4['task_id'], torch.tensor(p4[4] + p5[4], dtype=torch.long)], dim=0)

obs_mean = obs.mean(dim=0)
obs_std = obs.std(dim=0).clamp(min=0.05)

out_path = Path(f'{_DATA}/mineral_v3_vla_4task/demos_6task_dualcam_v5.pt')
torch.save({
    'head_u8': head, 'wrist_u8': wrist, 'obs': obs, 'chunk': chunk, 'task_id': tid,
    'obs_mean': obs_mean, 'obs_std': obs_std,
    'task_names': TASK_NAMES_6, 'task_prompts': TASK_PROMPTS_6, 'H': H, 'chunk_scale': CHUNK_SCALE,
}, out_path)
counts = {TASK_NAMES_6[i]: int((tid == i).sum().item()) for i in range(6)}
print(f'[SAVED V5 6-TASK] {out_path} | total={len(tid)} | per_task={counts} | size={out_path.stat().st_size/1e9:.2f}GB', flush=True)

"""Replace latch16 open-loop demos in demos_4task_dualcam_v3.pt with P0-PPO latch16 expert demos (ckpt_iter1300.pt)."""
import os
os.environ['MUJOCO_GL'] = 'egl'
import sys, time
from pathlib import Path
import torch

sys.path.insert(0, '/home/zjh/mineral_v3_rl_latch16')
sys.path.insert(0, '/home/zjh/mineral_v3_rl_multi5')
sys.path.insert(0, '/home/zjh/mineral_v3_vla_4task')

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from train_ppo_gpu_v2 import ActorCritic, RunningMeanStdGPU
from dual_cam_render import DualCamEGLRenderer
from collect_4task_demos import TASK_PROMPTS, TASK_NAMES, H, CHUNK_SCALE, extract_privfree_obs, get_qcan_indep
from collect_4task_dualcam_v2 import pack_dual

t0 = time.perf_counter()
N = 192
stride_t = 1
env = MineralV3Latch16GPUEnvV2(
    num_envs=N, side='left', sim_dt=0.001, substeps=20, max_steps=120,
    rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=401,
)
ren = DualCamEGLRenderer(env.solver.mj_model, 'latch16', width=224, height=224)
ckpt = torch.load('/home/zjh/mineral_v3_rl_latch16/runs/left_n1024_p0_ft/ckpt_iter1300.pt', map_location='cuda:0', weights_only=False)
ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
ac.load_state_dict(ckpt['model'])
ac.eval()
obs_rms = RunningMeanStdGPU((env.obs_dim,), torch.device('cuda:0'))
obs_rms.mean = ckpt['obs_rms']['mean'].to('cuda:0'); obs_rms.var = ckpt['obs_rms']['var'].to('cuda:0'); obs_rms.count = ckpt['obs_rms']['count'].to('cuda:0')

obs = env.reset_all()
fin = torch.zeros(N, dtype=torch.bool, device='cuda:0')
passed = torch.zeros(N, dtype=torch.bool, device='cuda:0')
phys_p = torch.zeros(N, dtype=torch.bool, device='cuda:0')
ep_len = torch.zeros(N, dtype=torch.int32, device='cuda:0')
ep_pen = torch.zeros(N, device='cuda:0')
all_h, all_w, all_obs_c, all_qcan, all_tgt = [], [], [], [], []

for step in range(120):
    with torch.no_grad():
        mean = ac.actor(obs_rms.normalize(obs))
        act = torch.clamp(mean, -1.0, 1.0)
    q_can = get_qcan_indep(env)
    tgt_indep = torch.clamp(q_can + act * env.act_scale, env.lo_all[env.indep_idx], env.hi_all[env.indep_idx])
    hu, wu = ren.render_batch_torch(env.q_view, torch.device('cpu'))
    all_h.append(hu); all_w.append(wu)
    all_obs_c.append(extract_privfree_obs(env).detach().cpu())
    all_qcan.append(q_can.detach().cpu())
    all_tgt.append(tgt_indep.detach().cpu())

    prev = fin.clone()
    obs, _, term, trunc, ex = env.step(act)
    if (term | trunc).any():
        for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
            if not prev[eid]:
                fin[eid] = True
                passed[eid] = bool(ex['ep_success'][ki].item() > 0.5)
                phys_p[eid] = bool(ex['ep_phys_pass'][ki].item() > 0.5)
                ep_pen[eid] = ex['ep_max_pen_mm'][ki]
                ep_len[eid] = step + 1
    if fin.all():
        break

pids = torch.nonzero(phys_p, as_tuple=False).squeeze(-1).tolist()
if len(pids) < 120:
    pids = torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist()
p0 = pack_dual(all_h, all_w, all_obs_c, all_qcan, all_tgt, pids, ep_len, 0, stride_t=stride_t, max_demos=160)
print(f'[DUAL V4 0: latch16 PPO] {int(passed.sum())}/{N} SR, {int(phys_p.sum())}/{N} STRICT PASS (pen={ep_pen[pids].mean():.2f}mm, len={ep_len[pids].float().mean():.1f}) -> {len(p0[0])} samples in {time.perf_counter()-t0:.1f}s', flush=True)
ren.close(); del env; torch.cuda.empty_cache()

# Merge with tasks 1, 2, 3 from demos_4task_dualcam_v3.pt
v3 = torch.load('/home/zjh/mineral_v3_vla_4task/demos_4task_dualcam_v3.pt', map_location='cpu', weights_only=False)
keep_mask = v3['task_id'] != 0
head = torch.cat([torch.stack(p0[0], dim=0), v3['head_u8'][keep_mask]], dim=0)
wrist = torch.cat([torch.stack(p0[1], dim=0), v3['wrist_u8'][keep_mask]], dim=0)
obs_all = torch.cat([torch.stack(p0[2], dim=0), v3['obs'][keep_mask]], dim=0)
chunk = torch.cat([torch.stack(p0[3], dim=0), v3['chunk'][keep_mask]], dim=0)
tid = torch.cat([torch.tensor(p0[4], dtype=torch.long), v3['task_id'][keep_mask]], dim=0)

obs_mean = obs_all.mean(dim=0)
obs_std = obs_all.std(dim=0).clamp(min=0.05)

out_path = Path('/home/zjh/mineral_v3_vla_4task/demos_4task_dualcam_v4.pt')
torch.save({
    'head_u8': head, 'wrist_u8': wrist, 'obs': obs_all, 'chunk': chunk, 'task_id': tid,
    'obs_mean': obs_mean, 'obs_std': obs_std,
    'task_names': TASK_NAMES, 'task_prompts': TASK_PROMPTS, 'H': H, 'chunk_scale': CHUNK_SCALE,
}, out_path)
counts = {TASK_NAMES[i]: int((tid == i).sum().item()) for i in range(4)}
print(f'[SAVED V4] {out_path} | total={len(tid)} | per_task={counts} | size={out_path.stat().st_size/1e9:.2f}GB', flush=True)

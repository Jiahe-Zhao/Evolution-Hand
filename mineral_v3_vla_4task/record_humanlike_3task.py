"""Record fixed-endframe HD Dual-Cam videos for humanlike latch16, handle13, fruit02 PPO experts."""
import os
os.environ['MUJOCO_GL'] = 'egl'
import subprocess, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, '/home/zjh/mineral_v3_rl_latch16')
sys.path.insert(0, '/home/zjh/mineral_v3_rl_multi5')
sys.path.insert(0, '/home/zjh/mineral_v3_vla_4task')

from env_latch16_humanlike import MineralV3Latch16GPUEnvV2
from env_humanlike_gpu import MineralV3Multi5GPUEnv as HumanlikeMultiEnv
from train_ppo_gpu_v2 import ActorCritic as LatchAC, RunningMeanStdGPU
from train_ppo_humanlike import ActorCritic as MultiAC
from dual_cam_render import DualCamEGLRenderer


def save_mp4(path, frames, fps):
    h, w, _ = frames[0].shape
    cmd = [
        'ffmpeg', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{w}x{h}', '-pix_fmt', 'rgb24', '-r', str(fps),
        '-i', '-', '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '18', '-movflags', '+faststart', str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def annotate(head_rgb, wrist_rgb, title, step_i, pen_mm, self_n, extra_txt):
    h, w, _ = head_rgb.shape
    bh = 34
    canvas = np.zeros((h + bh, w * 2 + 4, 3), dtype=np.uint8)
    canvas[:, :] = (24, 26, 32)
    canvas[bh:, :w] = head_rgb
    canvas[bh:, w + 4:] = wrist_rgb
    canvas[bh:, w:w + 4] = (70, 75, 88)
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.text((10, 9), f"HUMANLIKE PPO | {title} | step={step_i} (t={step_i*0.02:.2f}s) | pen={pen_mm:.2f}mm self={self_n:.2f}N | {extra_txt}", fill=(240, 244, 250))
    draw.text((10, bh + 8), "Fixed Head Cam", fill=(255, 230, 120))
    draw.text((w + 14, bh + 8), "Palmar Wrist Cam", fill=(130, 235, 255))
    return np.asarray(img)


def main():
    out_dir = Path('/home/zjh/mineral_v3_vla_4task/runs/humanlike_videos')
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')

    # 1. latch16 humanlike
    N = 16
    env = MineralV3Latch16GPUEnvV2(num_envs=N, side='left', sim_dt=0.001, substeps=20, max_steps=160, rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999)
    ren = DualCamEGLRenderer(env.solver.mj_model, 'latch16', width=384, height=384)
    ckpt = torch.load('/home/zjh/mineral_v3_rl_latch16/runs_humanlike/latch16/ckpt_iter0500.pt', map_location=device, weights_only=False)
    ac = LatchAC(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(ckpt['model']); ac.eval()
    obs_rms = RunningMeanStdGPU((env.obs_dim,), device)
    obs_rms.mean = ckpt['obs_rms']['mean'].to(device)
    obs_rms.var = ckpt['obs_rms']['var'].to(device)
    obs_rms.count = ckpt['obs_rms']['count'].to(device)

    obs = env.reset_all()
    fin = torch.zeros(N, dtype=torch.bool, device=device)
    sr = torch.zeros(N, dtype=torch.bool, device=device)
    pen = torch.zeros(N, device=device)
    slf = torch.zeros(N, device=device)
    el = torch.zeros(N, dtype=torch.int32, device=device)
    q_hist = [env.q_view.detach().cpu().numpy().copy()]
    pen_hist = [np.zeros(N, dtype=np.float32)]
    self_hist = [np.zeros(N, dtype=np.float32)]

    for step in range(env.max_steps):
        with torch.no_grad():
            act = torch.clamp(ac.actor(obs_rms.normalize(obs)), -1.0, 1.0)
        prev = fin.clone()
        obs, _, term, trunc, ex = env.step(act)
        # Use pre-reset snapshot last_done_q so end frame NEVER snaps back!
        q_snap = env.last_done_q.detach().cpu().numpy().copy()
        q_hist.append(q_snap)
        pen_hist.append(env.ep_max_pen_mm.detach().cpu().numpy().copy())
        self_hist.append(env.ep_max_self_n.detach().cpu().numpy().copy())
        if (term | trunc).any():
            for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                if not prev[eid]:
                    fin[eid] = True
                    sr[eid] = ex['ep_success'][ki] > 0.5
                    pen[eid] = ex['ep_max_pen_mm'][ki]
                    slf[eid] = ex['ep_max_self_n'][ki]
                    el[eid] = step + 1
        if fin.all():
            break
    cands = sorted(range(N), key=lambda i: (0 if sr[i] else 1, float(pen[i].item())))
    bi = cands[0]; L = int(el[bi].item())
    frames = []
    for t in range(min(L + 1, len(q_hist))):
        q_one = torch.tensor(q_hist[t][bi:bi+1], dtype=torch.float32)
        hu, wu = ren.render_batch_torch(q_one, torch.device('cpu'))
        st = ('SUCCESS' if sr[bi] else 'RUN') if t >= L else 'RUNNING'
        frames.append(annotate(hu[0].permute(1,2,0).numpy(), wu[0].permute(1,2,0).numpy(), 'latch16 Humanlike', t, float(pen[bi]) if t>=L else float(pen_hist[t][bi]), float(slf[bi]) if t>=L else float(self_hist[t][bi]), st))
    for _ in range(20): frames.append(frames[-1])
    save_mp4(out_dir / 'humanlike_0_latch16.mp4', frames, 25)
    print(f'[HL VID latch16 ] det_SR={sr.float().mean()*100:.1f}% | best pen={pen[bi]:.2f}mm self={slf[bi]:.2f}N | steps={L}', flush=True)
    ren.close(); del env; torch.cuda.empty_cache()

    # 2 & 3. handle13 & fruit02 humanlike (check s2, fallback s1)
    for idx, sc, title in [(2, 'handle13', 'handle13 Humanlike'), (4, 'fruit02', 'fruit02 Humanlike')]:
        ck_p = f'/home/zjh/mineral_v3_rl_multi5/runs_humanlike/{sc}_s2/ckpt_best.pt'
        if not Path(ck_p).exists():
            ck_p = f'/home/zjh/mineral_v3_rl_multi5/runs_humanlike/{sc}_s1/ckpt_best.pt'
        env = HumanlikeMultiEnv(sc, num_envs=N, seed=999)
        ren = DualCamEGLRenderer(env.solver.mj_model, sc, width=384, height=384)
        ac = MultiAC(env.obs_dim, env.act_dim).cuda()
        ac.load_state_dict(torch.load(ck_p, map_location=device, weights_only=False)['model']); ac.eval()
        obs = env.reset_all()
        q_hist = [env.q_view.detach().cpu().numpy().copy()]
        pen_hist = [np.zeros(N, dtype=np.float32)]
        self_hist = [np.zeros(N, dtype=np.float32)]
        lift_hist = [np.zeros(N, dtype=np.float32)]
        bname = 'item' if sc == 'handle13' else 'fruit'
        z0 = float(env.init_key_pos[0, 2].item())
        for step in range(100):
            with torch.no_grad():
                act = torch.clamp(ac.act_deterministic(obs), -1.0, 1.0)
            obs, _, _, _, _ = env.step(act)
            q_hist.append(env.last_done_q.detach().cpu().numpy().copy())
            pen_hist.append(env.ep_max_pen_mm.detach().cpu().numpy().copy())
            self_hist.append(env.ep_max_self_n.detach().cpu().numpy().copy())
            cur_l = (env.bq_view[:, env.body_ids[bname], 2] - z0) * 1000.0
            lift_hist.append(cur_l.detach().cpu().numpy().copy())
        # Pick env with best final sustained lift (mean of last 30 steps) and lowest pen
        sust_lift = np.mean(lift_hist[-30:], axis=0)
        bi = int(np.argmax(sust_lift - 5.0 * pen_hist[-1]))
        frames = []
        for t in range(len(q_hist)):
            q_one = torch.tensor(q_hist[t][bi:bi+1], dtype=torch.float32)
            hu, wu = ren.render_batch_torch(q_one, torch.device('cpu'))
            frames.append(annotate(hu[0].permute(1,2,0).numpy(), wu[0].permute(1,2,0).numpy(), title, t, float(pen_hist[t][bi]), float(self_hist[t][bi]), f'lift={lift_hist[t][bi]:.1f}mm'))
        for _ in range(15): frames.append(frames[-1])
        save_mp4(out_dir / f'humanlike_{idx}_{sc}.mp4', frames, 25)
        print(f'[HL VID {sc:8s}] sust_lift={sust_lift[bi]:.1f}mm (mean={sust_lift.mean():.1f}mm) | pen={pen_hist[-1][bi]:.2f}mm self={self_hist[-1][bi]:.2f}N', flush=True)
        ren.close(); del env; torch.cuda.empty_cache()

if __name__ == '__main__':
    main()

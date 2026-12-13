import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ['MUJOCO_GL'] = 'egl'
import subprocess, sys
import numpy as np
import torch
from PIL import Image, ImageDraw


from env_humanlike_gpu import MineralV3Multi5GPUEnv as HumanlikeMultiEnv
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
    draw.text((10, 9), f"HL-V2 PPO | {title} | step={step_i} (t={step_i*0.02:.2f}s) | pen={pen_mm:.2f}mm self={self_n:.2f}N | {extra_txt}", fill=(240, 244, 250))
    draw.text((10, bh + 8), "Fixed Head Cam", fill=(255, 230, 120))
    draw.text((w + 14, bh + 8), "Palmar Wrist Cam", fill=(130, 235, 255))
    return np.asarray(img)


def main():
    out_dir = Path(f'{_DATA}/mineral_v3_vla_4task/runs/humanlike_v2_videos')
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    N = 32

    for idx, sc, title in [(2, 'handle13', 'handle13 HL-V2'), (4, 'fruit02', 'fruit02 HL-V2')]:
        ck_p = f'{_DATA}/mineral_v3_rl_multi5/runs_humanlike_v2/{sc}_s2/ckpt_best.pt'
        if not Path(ck_p).exists():
            ck_p = f'{_DATA}/mineral_v3_rl_multi5/runs_humanlike_v2/{sc}_s1/ckpt_best.pt'
        env = HumanlikeMultiEnv(sc, num_envs=N, seed=999)
        ren = DualCamEGLRenderer(env.solver.mj_model, sc, width=384, height=384)
        ac = MultiAC(env.obs_dim, env.act_dim).cuda()
        ac.load_state_dict(torch.load(ck_p, map_location=device, weights_only=False)['model']); ac.eval()

        obs = env.reset_all()
        fin = torch.zeros(N, dtype=torch.bool, device=device)
        sr = torch.zeros(N, dtype=torch.bool, device=device)
        pp = torch.zeros(N, dtype=torch.bool, device=device)
        pen = torch.zeros(N, device=device)
        slf = torch.zeros(N, device=device)
        el = torch.zeros(N, dtype=torch.int32, device=device)
        q_hist = [env.q_view.detach().cpu().numpy().copy()]
        pen_hist = [np.zeros(N, dtype=np.float32)]
        self_hist = [np.zeros(N, dtype=np.float32)]
        lift_hist = [np.zeros(N, dtype=np.float32)]
        bname = 'item' if sc == 'handle13' else 'fruit'
        z0 = float(env.init_key_pos[0, 2].item())

        for step in range(env.max_steps):
            with torch.no_grad():
                act = torch.clamp(ac.act_deterministic(obs), -1.0, 1.0)
            prev = fin.clone()
            obs, _, term, trunc, ex = env.step(act)
            q_hist.append(env.last_done_q.detach().cpu().numpy().copy())
            pen_hist.append(env.ep_max_pen_mm.detach().cpu().numpy().copy())
            self_hist.append(env.ep_max_self_n.detach().cpu().numpy().copy())
            cur_l = (env.bq_view[:, env.body_ids[bname], 2] - z0) * 1000.0
            lift_hist.append(cur_l.detach().cpu().numpy().copy())
            if ex:
                for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                    if not prev[eid]:
                        fin[eid] = True
                        sr[eid] = ex['ep_success'][ki] > 0.5
                        pp[eid] = ex['ep_phys_pass'][ki] > 0.5
                        pen[eid] = ex['ep_max_pen_mm'][ki]
                        slf[eid] = ex['ep_max_self_n'][ki]
                        el[eid] = step + 1
            if fin.all():
                break
        pen = torch.where(fin, pen, env.ep_max_pen_mm)
        slf = torch.where(fin, slf, env.ep_max_self_n)
        el = torch.where(fin, el, torch.full_like(el, env.max_steps))

        cands = sorted(range(N), key=lambda i: (0 if pp[i] else (1 if sr[i] else 2), float(pen[i].item())))
        bi = cands[0]
        L = min(int(el[bi].item()), 120)
        st_fin = 'STRICT PASS' if pp[bi] else ('20-STEP HOLD OK' if sr[bi] else f'lift={lift_hist[L][bi]:.1f}mm')
        frames = []
        for t in range(min(L + 1, len(q_hist))):
            q_one = torch.tensor(q_hist[t][bi:bi+1], dtype=torch.float32)
            hu, wu = ren.render_batch_torch(q_one, torch.device('cpu'))
            p_now = float(pen[bi]) if t >= L else float(pen_hist[t][bi])
            s_now = float(slf[bi]) if t >= L else float(self_hist[t][bi])
            ex_t = st_fin if t >= L else f'lift={lift_hist[t][bi]:.1f}mm'
            frames.append(annotate(hu[0].permute(1,2,0).numpy(), wu[0].permute(1,2,0).numpy(), title, t, p_now, s_now, ex_t))
        for _ in range(18): frames.append(frames[-1])
        save_mp4(out_dir / f'humanlike_v2_{idx}_{sc}.mp4', frames, 25)
        print(f'[HL-V2 VID {sc:8s}] det_SR={sr.float().mean()*100:5.1f}% PASS={pp.float().mean()*100:5.1f}% | best: pen={pen[bi]:.2f}mm self={slf[bi]:.2f}N steps={L} | mean_pen={pen.mean():.2f}mm', flush=True)
        ren.close(); del env; torch.cuda.empty_cache()

if __name__ == '__main__':
    main()

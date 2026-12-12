"""Record fixed-endframe HD Dual-Cam videos + 2x3 grid + 6-row contact sheet for V6 Humanlike 6-task VLA."""
import os
os.environ["MUJOCO_GL"] = "egl"

import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/zjh/mineral_v3_rl_latch16")
sys.path.insert(0, "/home/zjh/mineral_v3_rl_multi5")
sys.path.insert(0, "/home/zjh/mineral_v3_vla_rft")
sys.path.insert(0, "/home/zjh/mineral_v3_vla_4task")

from env_latch16_humanlike import MineralV3Latch16GPUEnvV2 as HumanlikeLatch16Env
from env_humanlike_gpu import MineralV3Multi5GPUEnv as HumanlikeMultiEnv
from env_multi9_gpu import MineralV3Multi5GPUEnv as MineralV3Multi9GPUEnv
from dual_cam_render import DualCamEGLRenderer
from smolvla_dualcam import DualCamMultiTaskSmolVLA
from train_4task_sft import HistoryBufferGPU, norm_obs
from collect_4task_demos import HIST_K, HIST_STRIDE, OBS_C_DIM, extract_privfree_obs, get_qcan_indep

TASK_NAMES = ["latch16", "keys17", "handle13", "pebble07", "fruit02", "nut15"]
EXEC_STEPS_MAP = {0: 2, 1: 4, 2: 4, 3: 4, 4: 2, 5: 2}


def save_mp4(frames, out_path, fps=25):
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def make_env(tid, N=16):
    if tid == 0:
        return HumanlikeLatch16Env(num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=120, rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999)
    elif tid == 1:
        return MineralV3Multi9GPUEnv("keys17", num_envs=N, seed=999)
    elif tid == 2:
        return HumanlikeMultiEnv("handle13", num_envs=N, seed=999)
    elif tid == 3:
        return MineralV3Multi9GPUEnv("pebble07", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999)
    elif tid == 4:
        return HumanlikeMultiEnv("fruit02", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999)
    else:
        return MineralV3Multi9GPUEnv("nut15", num_envs=N, seed=999)


def main():
    device = torch.device("cuda:0")
    ckpt_path = "/home/zjh/mineral_v3_vla_4task/runs/dualcam_6task_v6_humanlike_sft6k_rft50/vla_dualcam6_v6_rft_best_pass.pt"
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy = DualCamMultiTaskSmolVLA(obs_dim=312, act_dim=27, task_prompts=ck["task_prompts"], chunk_size=8, unfreeze_last_k=0, init_std=0.008)
    policy.load_state_dict(ck["model"])
    policy.eval()
    obs_mean = ck["obs_mean"].to(device)
    obs_std = ck["obs_std"].to(device)
    chunk_scale = torch.as_tensor(ck["chunk_scale"], dtype=torch.float32, device=device)

    out_dir = Path("/home/zjh/mineral_v3_vla_4task/videos_v6_humanlike")
    out_dir.mkdir(parents=True, exist_ok=True)
    N = 16
    all_mp4s = []
    sheet_rows = []

    for tid in range(6):
        sc = TASK_NAMES[tid]
        env = make_env(tid, N=N)
        ren_obs = DualCamEGLRenderer(env.solver.mj_model, sc, width=224, height=224)
        ren_hd  = DualCamEGLRenderer(env.solver.mj_model, sc, width=384, height=384)
        tid_t = torch.full((N,), tid, dtype=torch.long, device=device)

        torch.manual_seed(999)
        env.reset_all()
        hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
        hb.reset(extract_privfree_obs(env))

        fin = torch.zeros(N, dtype=torch.bool, device=device)
        res_sr = torch.zeros(N, dtype=torch.bool, device=device)
        res_pass = torch.zeros(N, dtype=torch.bool, device=device)
        res_pen = torch.zeros(N, device=device)
        res_self = torch.zeros(N, device=device)
        max_lift = torch.zeros(N, device=device)

        q_trajs = [[env.q_view[i:i+1].detach().cpu().numpy().copy()] for i in range(N)]
        pen_trajs = [[0.0] for _ in range(N)]
        slf_trajs = [[0.0] for _ in range(N)]

        max_s = 120 if sc == "pebble07" else env.max_steps
        ex_steps = EXEC_STEPS_MAP[tid]
        step = 0
        with torch.no_grad():
            while step < max_s and not fin.all():
                hu, wu = ren_obs.render_batch_torch(env.q_view, device)
                nobs = norm_obs(hb.get(), obs_mean, obs_std)
                q_anchor = get_qcan_indep(env).clone()
                mean, _ = policy.forward(hu, wu, nobs, tid_t)

                for k in range(ex_steps):
                    if step >= max_s:
                        break
                    q_now = get_qcan_indep(env)
                    tgt = q_anchor + mean[:, k, :] * chunk_scale
                    act = torch.clamp((tgt - q_now) / env.act_scale, -1.0, 1.0)
                    prev = fin.clone()
                    _, _, term, trunc, ex = env.step(act)
                    step += 1
                    hb.push(extract_privfree_obs(env))
                    if sc == "pebble07":
                        cur_l = (env.bq_view[:, env.body_ids["item"], 2] - env.init_key_pos[0, 2]) * 1000.0
                        max_lift = torch.maximum(max_lift, cur_l)
                    if (term | trunc).any():
                        for ki, eid in enumerate(torch.nonzero(term | trunc, as_tuple=False).squeeze(-1).tolist()):
                            if not prev[eid]:
                                fin[eid] = True
                                res_sr[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                                res_pass[eid] = bool(ex["ep_phys_pass"][ki].item() > 0.5)
                                res_pen[eid] = ex["ep_max_pen_mm"][ki]
                                res_self[eid] = ex["ep_max_self_n"][ki]
                                q_use = env.last_done_q[eid:eid+1].detach().cpu().numpy().copy() if hasattr(env, "last_done_q") else env.q_view[eid:eid+1].detach().cpu().numpy().copy()
                                q_trajs[eid].append(q_use)
                                pen_trajs[eid].append(float(res_pen[eid].item()))
                                slf_trajs[eid].append(float(res_self[eid].item()))
                    for i in range(N):
                        if not fin[i]:
                            q_trajs[i].append(env.q_view[i:i+1].detach().cpu().numpy().copy())
                            pen_trajs[i].append(float(env.ep_max_pen_mm[i].item()))
                            slf_trajs[i].append(float(env.ep_max_self_n[i].item()))
                if fin.all():
                    break

        res_pen = torch.where(fin, res_pen, env.ep_max_pen_mm)
        res_self = torch.where(fin, res_self, env.ep_max_self_n)
        if sc == "pebble07":
            res_sr = max_lift >= 12.0
            res_pass = res_sr & (res_pen < 0.80) & (res_self < 1.00)

        # Pick cleanest env: PASS > SR > lowest pen
        order = sorted(range(N), key=lambda i: (0 if res_pass[i] else (1 if res_sr[i] else 2), float(res_pen[i].item())))
        bi = order[0]
        status_str = "STRICT PASS" if res_pass[bi] else ("SR OK" if res_sr[bi] else "FAIL")
        print(f"[V6 VID {tid}: {sc:8s}] SR={res_sr.float().mean()*100:5.1f}% PASS={res_pass.float().mean()*100:5.1f}% | best=#{bi} {status_str} pen={res_pen[bi]:.2f}mm self={res_self[bi]:.2f}N steps={len(q_trajs[bi])-1}", flush=True)

        frames = []
        T = len(q_trajs[bi])
        for t in range(T):
            qt = torch.tensor(q_trajs[bi][t], dtype=torch.float32, device=device)
            hd_h, hd_w = ren_hd.render_batch_torch(qt, device)
            combo = np.concatenate([hd_h[0].permute(1, 2, 0).cpu().numpy(), hd_w[0].permute(1, 2, 0).cpu().numpy()], axis=1)
            banner = np.full((34, combo.shape[1], 3), 22, dtype=np.uint8)
            im = Image.fromarray(np.concatenate([banner, combo], axis=0))
            dr = ImageDraw.Draw(im)
            st = status_str if t == T - 1 else f"t={t*0.02:.2f}s"
            dr.text((8, 9), f"V6 Humanlike | {tid}: {sc} | step={t:3d} | pen={pen_trajs[bi][t]:.2f}mm self={slf_trajs[bi][t]:.2f}N | {st}", fill=(240, 240, 240))
            frames.append(np.array(im))
        for _ in range(20):
            frames.append(frames[-1])
        mp4_p = out_dir / f"v6_humanlike_{tid}_{sc}.mp4"
        save_mp4(frames, mp4_p, fps=25)
        all_mp4s.append(mp4_p)

        # 4 keyframes for contact sheet
        picks = [0, int(T * 0.35), int(T * 0.70), T - 1]
        row = Image.new("RGB", (frames[0].shape[1] * 4, frames[0].shape[0]))
        for k, idx_f in enumerate(picks):
            row.paste(Image.fromarray(frames[idx_f]), (k * frames[0].shape[1], 0))
        sheet_rows.append(row.resize((row.width // 2, row.height // 2), Image.LANCZOS))
        ren_obs.close(); ren_hd.close(); del env; torch.cuda.empty_cache()

    # Save 6-row contact sheet
    sheet = Image.new("RGB", (sheet_rows[0].width, sheet_rows[0].height * 6))
    for r_i, row in enumerate(sheet_rows):
        sheet.paste(row, (0, r_i * row.height))
    sheet.save(out_dir / "v6_humanlike_6task_check.png")

    # Build 2x3 grid video with ffmpeg
    grid_mp4 = out_dir / "v6_humanlike_6task_grid.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(all_mp4s[0]), "-i", str(all_mp4s[1]), "-i", str(all_mp4s[2]),
        "-i", str(all_mp4s[3]), "-i", str(all_mp4s[4]), "-i", str(all_mp4s[5]),
        "-filter_complex",
        "[0:v]scale=480:-2[v0];[1:v]scale=480:-2[v1];[2:v]scale=480:-2[v2];"
        "[3:v]scale=480:-2[v3];[4:v]scale=480:-2[v4];[5:v]scale=480:-2[v5];"
        "[v0][v1][v2]hstack=inputs=3[top];[v3][v4][v5]hstack=inputs=3[bot];"
        "[top][bot]vstack=inputs=2[v]",
        "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        str(grid_mp4),
    ]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
    print(f"DONE! Grid: {grid_mp4} ({grid_mp4.stat().st_size//1024}KB) | Check: {out_dir / "v6_humanlike_6task_check.png"}", flush=True)


if __name__ == "__main__":
    main()

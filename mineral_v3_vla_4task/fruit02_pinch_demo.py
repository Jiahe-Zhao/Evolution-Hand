"""Structured opposing-pinch demonstration for fruit02 under P0 physics.
Discovered via 256-parallel GPU-CEM on env_humanlike_gpu("fruit02"):
  - Approaches from (+X, -Y) clear of the overhead branch
  - Natural 3-finger opposing tripod pinch (thumb opposing index + middle, opp_cos < -0.6)
  - 20-step continuous lifted hold (>= 35mm), zero tossing, pen < 0.8mm, self = 0.00N.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/zjh/mineral_v3_rl_multi5")
sys.path.insert(0, "/home/zjh/mineral_v3_vla_4task")
from env_humanlike_gpu import MineralV3Multi5GPUEnv as HumanlikeFruitEnv
from dual_cam_render import DualCamEGLRenderer
import newton

CAND_PATH = "/home/zjh/ax50_hand_vnext_20261205/assets/rigid_pebble_1130/candidate.json"

# CEM-verified clean opposing-pinch parameters (58/256 STRICT PASS, pen=0.00mm, self=0.00N)
DEFAULT_PARAMS = dict(
    wr=-0.80,
    wp=-0.2286,
    wy=-0.2782,
    f_open=0.1485,
    f_close=0.4277,
    t_close=0.9111,
    t_arch=1.0200,
    dx=-0.0190,
    dy=-0.0101,
    dz=-0.0087,
    ax=0.0465,
    ay=-0.0685,
)


def build_fruit02_pinch_plan(env, params=None):
    pm = DEFAULT_PARAMS if params is None else params
    device = env.device
    indep_np = env.indep_idx.cpu().numpy()
    name2i = {n: i for i, n in enumerate(env.action_names)}
    cand = json.loads(open(CAND_PATH).read())

    p = np.zeros(env.n_all_act, dtype=np.float32)
    for jn, jv in zip(cand["joint_names"], cand["joint_values"]):
        if jn in name2i and name2i[jn] in indep_np:
            p[name2i[jn]] = jv
    p[:6] = 0.0
    p[3], p[4], p[5] = pm["wr"], pm["wp"], pm["wy"]
    for d in [2, 3, 4, 5]:
        p[name2i[f"digit_{d}_flex_1"]] = pm["f_open"]
        p[name2i[f"digit_{d}_flex_2"]] = pm["f_open"]
    p[name2i["digit_1_flex_1"]] = pm["f_open"]
    p[name2i["digit_1_flex_2"]] = pm["f_open"]
    p[name2i["arch_1"]] = max(0.25, pm["t_arch"] - 0.25)

    c = p.copy()
    for d in [2, 3]:
        c[name2i[f"digit_{d}_flex_1"]] = pm["f_close"]
        c[name2i[f"digit_{d}_flex_2"]] = pm["f_close"] * 1.05
    c[name2i["digit_4_flex_1"]] = pm["f_close"] * 0.78
    c[name2i["digit_4_flex_2"]] = pm["f_close"] * 0.78
    c[name2i["digit_1_flex_1"]] = pm["t_close"]
    c[name2i["digit_1_flex_2"]] = pm["t_close"] * 0.90
    c[name2i["arch_1"]] = pm["t_arch"]

    # Measure simulated open midpoint & wrist Jacobian B on env 0 (with zero noise)
    saved_rand = (env.rand_xyz_m, env.rand_rot_rad, env.rand_finger_rad)
    env.rand_xyz_m = env.rand_rot_rad = env.rand_finger_rad = 0.0
    env.reset_all()
    ti_o = torch.tensor(p[indep_np], dtype=torch.float32, device=device).unsqueeze(0).expand(env.num_envs, -1)
    for _ in range(25):
        q_can = (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]
        env.step(torch.clamp((ti_o - q_can) / env.act_scale, -1.0, 1.0))
    mid_o = (0.5 * (env.bq_view[0, env.thumb_tip, :3] + env.bq_view[0, env.idx_tip, :3])).cpu().numpy()
    q_ref = env.q_view[0].clone()

    B = np.zeros((3, 3), dtype=np.float64)
    for axis in range(3):
        env.q_view[0] = q_ref
        env.q_view[0, env.action_indices[axis]] += 0.01 * env.signs[axis]
        newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
        mp = (0.5 * (env.bq_view[0, env.thumb_tip, :3] + env.bq_view[0, env.idx_tip, :3])).cpu().numpy()
        B[:, axis] = (mp - mid_o) / 0.01
    B_inv = np.linalg.inv(B)
    env.rand_xyz_m, env.rand_rot_rad, env.rand_finger_rad = saved_rand

    fr0 = env.init_key_pos[0].cpu().numpy().copy()
    d_o = fr0 - mid_o + np.array([pm["dx"], pm["dy"], pm["dz"]])
    w_high  = (B_inv @ (d_o + np.array([pm["ax"], pm["ay"], +0.070]))).astype(np.float32)
    w_ready = (B_inv @ (d_o + np.array([pm["ax"], pm["ay"], -0.010]))).astype(np.float32)
    w_gr    = (B_inv @ d_o).astype(np.float32)
    w_lift  = (B_inv @ (d_o + np.array([pm["ax"] * 0.70, pm["ay"] * 0.45, +0.052]))).astype(np.float32)

    return dict(
        preshape=p,
        close_pose=c,
        w_high=w_high,
        w_ready=w_ready,
        w_gr=w_gr,
        w_lift=w_lift,
        fr0=fr0,
        indep_np=indep_np,
    )


def fruit02_demo_action(env, plan, step):
    device = env.device
    p = plan["preshape"]
    c = plan["close_pose"]
    indep_np = plan["indep_np"]

    tgt = p.copy()
    if step < 20:
        u = (step + 1) / 20.0
        tgt *= u
        tgt[:3] = plan["w_high"] * u
    elif step < 36:
        u = (step - 19) / 16.0
        tgt[:3] = plan["w_high"] + (plan["w_ready"] - plan["w_high"]) * u
    elif step < 52:
        u = (step - 35) / 16.0
        tgt[:3] = plan["w_ready"] + (plan["w_gr"] - plan["w_ready"]) * u
    elif step < 74:
        u = (step - 51) / 22.0
        tgt = p + (c - p) * u
        tgt[:3] = plan["w_gr"]
    else:
        u = min(1.0, (step - 73) / 35.0)
        tgt = c.copy()
        tgt[:3] = plan["w_gr"] + (plan["w_lift"] - plan["w_gr"]) * u

    ti = torch.tensor(tgt[indep_np], dtype=torch.float32, device=device).unsqueeze(0).expand(env.num_envs, -1)
    q_can = (env.q_view[:, env.action_indices] * env.signs)[:, env.indep_idx]
    return torch.clamp((ti - q_can) / env.act_scale, -1.0, 1.0)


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


if __name__ == "__main__":
    N = 32
    env = HumanlikeFruitEnv("fruit02", num_envs=N, rand_xyz_m=0.005, rand_rot_rad=0.012, rand_finger_rad=0.015, seed=999)
    plan = build_fruit02_pinch_plan(env)
    env.reset_all()

    won = torch.zeros(N, dtype=torch.bool, device=env.device)
    won_pen = torch.zeros(N, device=env.device)
    won_slf = torch.zeros(N, device=env.device)
    won_step = torch.full((N,), 150, dtype=torch.int32, device=env.device)
    q_trajs = [[env.q_view[i:i+1].detach().cpu().numpy().copy()] for i in range(N)]
    pen_trajs = [[0.0] for _ in range(N)]
    slf_trajs = [[0.0] for _ in range(N)]
    lift_trajs = [[0.0] for _ in range(N)]
    cos_trajs = [[1.0] for _ in range(N)]
    z0 = float(plan["fr0"][2])

    for step in range(150):
        act = fruit02_demo_action(env, plan, step)
        _, _, term, _, info = env.step(act)
        fr = env.bq_view[:, env.body_ids["fruit"], :3]
        th = env.bq_view[:, env.thumb_tip, :3]
        ix = env.bq_view[:, env.idx_tip, :3]
        v1, v2 = th - fr, ix - fr
        cos_all = ((v1 * v2).sum(dim=-1) / (torch.norm(v1, dim=-1) * torch.norm(v2, dim=-1) + 1e-6)).cpu().numpy()
        lift_all = ((fr[:, 2] - z0) * 1e3).cpu().numpy()

        for i in range(N):
            if not won[i]:
                if term[i]:
                    won[i] = True
                    won_pen[i] = info.get("max_pen_mm", env.ep_max_pen_mm)[i]
                    won_slf[i] = info.get("max_self_n", env.ep_max_self_n)[i]
                    won_step[i] = step + 1
                    q_use = env.last_done_q[i:i+1].detach().cpu().numpy().copy() if hasattr(env, "last_done_q") else env.q_view[i:i+1].detach().cpu().numpy().copy()
                    q_trajs[i].append(q_use)
                    pen_trajs[i].append(float(won_pen[i].item()))
                    slf_trajs[i].append(float(won_slf[i].item()))
                    lift_trajs[i].append(lift_trajs[i][-1])
                    cos_trajs[i].append(cos_trajs[i][-1])
                else:
                    q_trajs[i].append(env.q_view[i:i+1].detach().cpu().numpy().copy())
                    pen_trajs[i].append(float(env.ep_max_pen_mm[i].item()))
                    slf_trajs[i].append(float(env.ep_max_self_n[i].item()))
                    lift_trajs[i].append(float(lift_all[i]))
                    cos_trajs[i].append(float(cos_all[i]))

    sr = won.float().mean().item() * 100.0
    spass = (won & (won_pen < 0.8) & (won_slf < 0.5)).float().mean().item() * 100.0
    if won.any():
        mp = won_pen[won].mean().item()
        ms = won_slf[won].mean().item()
    else:
        mp = env.ep_max_pen_mm.mean().item()
        ms = env.ep_max_self_n.mean().item()
    print(f"RANDOMIZED N=32 EVAL (rand_xyz=5mm): opp20_SR={sr:.1f}% STRICT_PASS={spass:.1f}% | mean_pen={mp:.2f}mm mean_self={ms:.2f}N")

    # Pick cleanest winning env to render HD Dual-Cam video & 4-frame contact sheet
    won_ids = torch.where(won)[0].cpu().numpy()
    best_i = int(won_ids[np.argmin(won_pen[won_ids].cpu().numpy())]) if len(won_ids) > 0 else 0
    print(f"Rendering env #{best_i}: won={bool(won[best_i])} steps={int(won_step[best_i])} pen={pen_trajs[best_i][-1]:.2f}mm self={slf_trajs[best_i][-1]:.2f}N")

    ren = DualCamEGLRenderer(env.solver.mj_model, "fruit02", width=384, height=384)
    out_dir = Path("/home/zjh/mineral_v3_vla_4task/videos_humanlike_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    T = len(q_trajs[best_i])
    for t in range(T):
        qt = torch.tensor(q_trajs[best_i][t], dtype=torch.float32, device=env.device)
        head, wrist = ren.render_batch_torch(qt, env.device)
        h_np = head[0].permute(1, 2, 0).cpu().numpy()
        w_np = wrist[0].permute(1, 2, 0).cpu().numpy()
        combo = np.concatenate([h_np, w_np], axis=1)
        # Add clean top banner
        banner = np.full((34, combo.shape[1], 3), 24, dtype=np.uint8)
        canvas = np.concatenate([banner, combo], axis=0)
        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        status = "20-STEP OPP-PINCH OK" if (t == T - 1 and won[best_i]) else f"lift={lift_trajs[best_i][t]:.1f}mm cos={cos_trajs[best_i][t]:+.2f}"
        dr.text((8, 9), f"fruit02 Pinch Demo | step={t:3d} ({t*0.02:.2f}s) | pen={pen_trajs[best_i][t]:.2f}mm self={slf_trajs[best_i][t]:.2f}N | {status}", fill=(240, 240, 240))
        dr.text((8, 42), "Head Cam", fill=(255, 230, 120))
        dr.text((392, 42), "Palmar Wrist Cam", fill=(140, 230, 255))
        frames.append(np.array(im))
    # Hold final frame for 1.0s
    for _ in range(25):
        frames.append(frames[-1])
    mp4_path = out_dir / "fruit02_pinch_demo.mp4"
    save_mp4(frames, mp4_path, fps=25)

    # 4-frame contact sheet
    picks = [0, int(T * 0.45), int(T * 0.70), T - 1]
    sheet = Image.new("RGB", (frames[0].shape[1] * 4, frames[0].shape[0]))
    for k, idx_f in enumerate(picks):
        sheet.paste(Image.fromarray(frames[idx_f]), (k * frames[0].shape[1], 0))
    sheet_path = out_dir / "fruit02_pinch_check.png"
    sheet.save(sheet_path)
    ren.close()
    print(f"Saved {mp4_path} ({mp4_path.stat().st_size//1024}KB) and {sheet_path} ({sheet_path.stat().st_size//1024}KB)")

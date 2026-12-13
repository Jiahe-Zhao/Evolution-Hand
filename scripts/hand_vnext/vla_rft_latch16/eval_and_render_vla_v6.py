"""Render Mineral v3 dual-view MP4 of SmolVLM2-500M Post-RFT VLA (v6) & plot SFT+RFT curves."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import os
os.environ["MUJOCO_GL"] = "egl"

import json
import subprocess
import numpy as np
import torch
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
sys.path.insert(0, f"{_ROOT}/mineral_v3_vla_rft")
sys.path.insert(0, f"{_ROOT}/scripts/hand_vnext")

from env_gpu_v2 import MineralV3Latch16GPUEnvV2
from fast_render import FastLatchEGLRenderer
from smolvla_model import SmolVLAChunkPolicy
from collect_natural_demos_v6 import strip_obs_v6 as strip_obs, HIST_K, HIST_STRIDE, OBS_C_DIM
from train_vla_v6 import HistoryBufferGPU, norm_obs, get_qcan_indep
import render_mineral_v3_latch as rml


def rollout_best_vla_episode(ckpt_path: Path):
    device = torch.device("cuda:0")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_mean, obs_std, chunk_scale = ckpt["obs_mean"].to(device), ckpt["obs_std"].to(device), ckpt["chunk_scale"].to(device)
    policy = SmolVLAChunkPolicy(obs_dim=376, act_dim=27, chunk_size=8, unfreeze_last_k=2, init_std=0.006).to(device)
    policy.load_state_dict(ckpt["model"])
    policy.eval()

    N = 32
    env = MineralV3Latch16GPUEnvV2(
        num_envs=N, side="left", sim_dt=0.001, substeps=20, max_steps=260,
        rand_xyz_m=0.010, rand_rot_rad=0.025, rand_finger_rad=0.03, seed=999,
    )
    renderer = FastLatchEGLRenderer(env.solver.mj_model, width=224, height=224)
    torch.manual_seed(999)
    obs = env.reset_all()
    hb = HistoryBufferGPU(N, OBS_C_DIM, HIST_K, HIST_STRIDE, device="cuda:0")
    hb.reset(strip_obs(obs))

    finished = torch.zeros(N, dtype=torch.bool, device=device)
    res_sr = torch.zeros(N, dtype=torch.bool, device=device)
    res_pass = torch.zeros(N, dtype=torch.bool, device=device)
    res_pen = torch.zeros(N, dtype=torch.float32, device=device)
    res_self = torch.zeros(N, dtype=torch.float32, device=device)
    res_len = torch.zeros(N, dtype=torch.int32, device=device)

    all_poses, all_bolt, all_lid, all_pen, all_self = [], [], [], [], []
    step = 0
    while step < env.max_steps and not finished.all():
        rgb = renderer.render_batch_torch(env.q_view, device)
        nobs = norm_obs(hb.get(), obs_mean, obs_std)
        q_anchor = get_qcan_indep(env).clone()
        with torch.no_grad():
            chunk, _, _, _ = policy.sample_chunk(rgb, nobs, deterministic=True)
        for k in range(4):
            if step >= env.max_steps:
                break
            desired = q_anchor + chunk[:, k, :] * chunk_scale
            act_k = torch.clamp((desired - get_qcan_indep(env)) / env.act_scale, -1.0, 1.0)
            prev_fin = finished.clone()
            obs, _, term, trunc, ex = env.step(act_k)
            hb.push(strip_obs(obs))

            # Record poses & metrics before auto-reset overwrites done envs
            all_poses.append(env.bq_view.detach().cpu().numpy().copy())
            all_bolt.append((env.q_view[:, env.slide_q] * 1000.0).detach().cpu().numpy().copy())
            all_lid.append(np.rad2deg(env.q_view[:, env.lid_q].detach().cpu().numpy().copy()))
            all_pen.append(env.step_max_pen_t.detach().cpu().numpy().copy())
            all_self.append(env.step_max_self_t.detach().cpu().numpy().copy())

            step += 1
            just_done = (term | trunc) & (~prev_fin)
            if just_done.any():
                done_ids = torch.nonzero(term | trunc, as_tuple=False).squeeze(-1)
                for ki, eid in enumerate(done_ids.tolist()):
                    if not prev_fin[eid]:
                        finished[eid] = True
                        res_sr[eid] = bool(ex["ep_success"][ki].item() > 0.5)
                        res_pass[eid] = bool(ex["ep_phys_pass"][ki].item() > 0.5)
                        res_pen[eid] = ex["ep_max_pen_mm"][ki]
                        res_self[eid] = ex["ep_max_self_n"][ki]
                        res_len[eid] = step
            if finished.all():
                break

    renderer.close()
    # Pick best PASS (or lowest-pen SR) episode
    best_eid = -1
    best_key = (-1, -1, -1e9)
    for eid in range(N):
        key = (int(res_pass[eid].item()), int(res_sr[eid].item()), -float(res_pen[eid].item()))
        if key > best_key:
            best_key = key
            best_eid = eid

    L = int(res_len[best_eid].item())
    # Exclude the final auto-reset frame (use up to L-1)
    T = max(1, L - 1)
    ep = dict(
        body_names=[str(n).rsplit("/", 1)[-1] for n in env.model.body_label[: env.body_stride]],
        poses=np.stack([p[best_eid] for p in all_poses[:T]], axis=0),
        bolt=np.array([b[best_eid] for b in all_bolt[:T]]),
        lid=np.array([l[best_eid] for l in all_lid[:T]]),
        pen=np.array([p[best_eid] for p in all_pen[:T]]),
        self_n=np.array([s[best_eid] for s in all_self[:T]]),
        max_pen=float(res_pen[best_eid].item()),
        max_self=float(res_self[best_eid].item()),
        is_pass=bool(res_pass[best_eid].item()),
        sr_pct=float(res_sr.float().mean().item() * 100),
        pass_pct=float(res_pass.float().mean().item() * 100),
    )
    print(f"[PICKED EID={best_eid}] T={T} ({T*0.02:.2f}s) | SR={ep['sr_pct']:.1f}% PASS={ep['pass_pct']:.1f}% | ep_pass={ep['is_pass']} max_pen={ep['max_pen']:.2f}mm max_self={ep['max_self']:.2f}N", flush=True)
    return ep


def render_vla_mp4(ep, out_mp4: Path):
    skin, target_names, rest = rml.build_skin("left", "mineral", ep["body_names"])
    poses = rml.map_poses(ep["poses"], ep["body_names"], target_names, rest)
    model, data, parts, q_bolt, q_lid = rml.load_object(rml.DEFAULT_XML)

    bolt, lid = ep["bolt"], ep["lid"]
    T = len(bolt)
    all_pts, obj_pts = [], []
    for at in np.linspace(0, T - 1, min(20, T), dtype=int):
        obj = rml.posed_object(data, parts, q_bolt, q_lid, bolt[at], lid[at])
        pts = np.concatenate([v for v, _, _, _ in obj])
        obj_pts.append(pts)
        all_pts.append(pts)
        all_pts.append(skin.update(poses[at])[0])
    cam_left = rml.fit_camera(np.concatenate(all_pts), [0.55, -0.75, 0.45])
    cam_right = rml.fit_camera(np.concatenate(obj_pts), [0.65, 0.65, 0.45])

    # Stride 2 @ 25fps = 1.0x real-time (~3.5s) + 15 hold frames
    indices = list(range(0, T, 2)) + [T - 1] * 15
    frames = []
    badge = "STRICT PASS" if ep["is_pass"] else "SUCCESS"
    for idx in indices:
        obj = rml.posed_object(data, parts, q_bolt, q_lid, bolt[idx], lid[idx])
        v, f = skin.update(poses[idx])
        meshes = obj + [(v, f, rml.HAND_COLOR, "hand")]
        im_l = rml.panel(meshes, cam_left)
        im_r = rml.panel(meshes, cam_right)
        w, h = im_l.size
        canvas = Image.new("RGB", (w * 2, h + 64), (248, 249, 251))
        canvas.paste(im_l, (0, 32))
        canvas.paste(im_r, (w, 32))
        draw = ImageDraw.Draw(canvas)
        title = f"Mineral v3 Left | SmolVLM2-500M VLA (SFT v6 + Per-Chunk RFT) | 1.0x RT | {badge} (pen={ep['max_pen']:.2f}mm, self={ep['max_self']:.2f}N)"
        foot = f"t={idx*0.02:.2f}s | bolt={bolt[idx]:.1f} mm (>8mm) | lid={lid[idx]:.1f} deg (>=60deg) | step_pen={ep['pen'][idx]:.2f} mm | step_self={ep['self_n'][idx]:.2f} N"
        draw.text((16, 8), title, fill=(20, 24, 31))
        draw.text((16, h + 38), foot, fill=(30, 64, 175))
        frames.append(canvas)

    w_tot, h_tot = frames[0].size
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w_tot}x{h_tot}", "-pix_fmt", "rgb24", "-r", "25",
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"[VIDEO SAVED] {out_mp4} ({len(frames)} frames, {out_mp4.stat().st_size/1024:.1f} KB)", flush=True)


def plot_curves(out_png: Path):
    h_pc = json.loads(Path(f"{_DATA}/mineral_v3_vla_rft/runs/smolvla_latch16_v6_perchunk_rft/history.json").read_text())
    h_un = json.loads(Path(f"{_DATA}/mineral_v3_vla_rft/runs/smolvla_latch16_v6_surgical_rft2/history.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=160)

    # Panel 1: SFT Ablation v1 -> v6
    labels = ["v1\ndelta", "v2\nchunk", "v3\nno-clock", "v4\nhist4", "v5\nno-fp", "v6\nclean-obs", "v6+RFT\nrnd30"]
    unls = [3.1, 15.6, 18.8, 28.1, 31.2, 100.0, 100.0]
    srs = [0.0, 0.0, 0.0, 0.0, 0.0, 96.9, 100.0]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, unls, 0.35, label="Unlock %", color="#60a5fa")
    axes[0].bar(x + 0.18, srs, 0.35, label="Success (SR %)", color="#10b981")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("%"); axes[0].set_title("SmolVLM2-500M VLA Progression (v1 -> v6+RFT)")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Online RFT Det Eval SR% (Frozen VLM Per-Chunk vs Unfrozen Episode GRPO)
    pc_det = [(0, h_pc[0]["sr_pct"])] + [(int(r["phase"].split("_")[-1]), r["sr_pct"]) for r in h_pc if r["phase"].startswith("det_eval_")]
    un_det = [(0, h_un[0]["sr_pct"])] + [(int(r["phase"].split("_")[-1]), r["sr_pct"]) for r in h_un if r["phase"].startswith("det_eval_")]
    axes[1].plot([p[0] for p in pc_det], [p[1] for p in pc_det], "o-", lw=2, color="#10b981", label="Frozen VLM + Per-Chunk RFT (0.86M)")
    axes[1].plot([p[0] for p in un_det], [p[1] for p in un_det], "s--", lw=2, color="#ef4444", label="Unfrozen LLM + Episode GRPO (32.3M)")
    axes[1].set_xlabel("RFT Round"); axes[1].set_ylabel("Deterministic SR (%)"); axes[1].set_ylim(0, 108)
    axes[1].set_title("RFT Stability: Per-Chunk (Frozen VLM) vs Unfrozen")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    # Panel 3: KL Divergence Comparison
    pc_kl = [(r["round"], r["kl_ref"]) for r in h_pc if r["phase"] == "rft"]
    un_kl = [(r["round"], r["kl_ref"]) for r in h_un if r["phase"] == "rft"]
    axes[2].plot([p[0] for p in pc_kl], [p[1] for p in pc_kl], "-", lw=2, color="#10b981", label="Frozen VLM + Per-Chunk (KL ~ 0.12)")
    axes[2].plot([p[0] for p in un_kl], [p[1] for p in un_kl], "--", lw=2, color="#ef4444", label="Unfrozen LLM (KL -> 1.00 collapse)")
    axes[2].set_xlabel("RFT Round"); axes[2].set_ylabel("KL(pi || pi_SFT)")
    axes[2].set_title("Policy Drift Control (KL to SFT Reference)")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png)
    print(f"[PLOT SAVED] {out_png}", flush=True)


if __name__ == "__main__":
    out_dir = Path(f"{_DATA}/mineral_v3_vla_rft/runs/smolvla_latch16_v6_perchunk_rft")
    ep = rollout_best_vla_episode(out_dir / "vla_rft_best.pt")
    render_vla_mp4(ep, out_dir / "mineral_v3_vla_v6_rft_pass.mp4")
    plot_curves(out_dir / "mineral_v3_vla_rft_v6_curves.png")

"""Deterministic offline evaluation (1000Hz & 4000Hz) + Mineral v3 MP4 video rendering."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA

import subprocess
import numpy as np
import torch

sys.path.insert(0, f"{_ROOT}/mineral_v3_rl_latch16")
from env_gpu_v2 import MineralV3Latch16GPUEnvV2, RAD2DEG
from train_ppo_gpu_v2 import ActorCritic, RunningMeanStdGPU

sys.path.insert(0, f"{_ROOT}/scripts/hand_vnext")
import render_mineral_v3_latch as rml
from PIL import Image, ImageDraw

CKPT_PATH = f"{_DATA}/mineral_v3_rl_latch16/runs/left_n2048_v2_2/ckpt_iter1100.pt"
OUT_DIR = Path(f"{_DATA}/mineral_v3_rl_latch16/runs/left_n2048_v2_2")


def eval_config(dt, substeps, iterations, n_envs=64, seed=20261208, record_best=False):
    ckpt = torch.load(CKPT_PATH, map_location="cuda:0")
    env = MineralV3Latch16GPUEnvV2(
        num_envs=n_envs, side="left", sim_dt=dt, substeps=substeps, iterations=iterations, seed=seed
    )
    ac = ActorCritic(env.obs_dim, env.act_dim).to("cuda:0")
    ac.load_state_dict(ckpt["model"])
    ac.eval()
    rms = RunningMeanStdGPU((env.obs_dim,), torch.device("cuda:0"))
    rms.mean = ckpt["obs_rms"]["mean"].to("cuda:0")
    rms.var = ckpt["obs_rms"]["var"].to("cuda:0")

    obs = env.reset_all()
    finished = torch.zeros(n_envs, dtype=torch.bool, device="cuda:0")
    res_sr = torch.zeros(n_envs, dtype=torch.bool, device="cuda:0")
    res_pass = torch.zeros(n_envs, dtype=torch.bool, device="cuda:0")
    res_unl = torch.zeros(n_envs, dtype=torch.bool, device="cuda:0")
    res_pen = torch.zeros(n_envs, dtype=torch.float32, device="cuda:0")
    res_self = torch.zeros(n_envs, dtype=torch.float32, device="cuda:0")
    res_bolt = torch.zeros(n_envs, dtype=torch.float32, device="cuda:0")
    res_lid = torch.zeros(n_envs, dtype=torch.float32, device="cuda:0")
    res_len = torch.zeros(n_envs, dtype=torch.int32, device="cuda:0")

    # Record trajectories for all envs so we can pick the cleanest passing episode
    rec_poses, rec_bolt, rec_lid, rec_pen, rec_self = [], [], [], [], []
    body_names = [str(n).rsplit("/", 1)[-1] for n in env.model.body_label[: env.body_stride]]

    with torch.no_grad():
        for step in range(env.max_steps):
            if record_best:
                rec_poses.append(env.bq_view.cpu().numpy().copy())
                rec_bolt.append((env.q_view[:, env.slide_q] * 1000.0).cpu().numpy().copy())
                rec_lid.append((env.q_view[:, env.lid_q] * RAD2DEG).cpu().numpy().copy())
                rec_pen.append(env.step_max_pen_t.cpu().numpy().copy())
                rec_self.append(env.step_max_self_t.cpu().numpy().copy())

            mean, _, _ = ac.forward(rms.normalize(obs))
            # Capture pre-reset stats for envs that finish on this step
            prev_finished = finished.clone()
            obs, _, term, trunc, ex = env.step(mean)
            just_done = (term | trunc) & (~prev_finished)
            if just_done.any():
                # Pull exact metrics from ex (ordered by nonzero(term|trunc))
                all_done_ids = torch.nonzero(term | trunc, as_tuple=False).squeeze(-1)
                for k_i, eid in enumerate(all_done_ids.tolist()):
                    if not prev_finished[eid]:
                        finished[eid] = True
                        res_sr[eid] = bool(ex["ep_success"][k_i].item() > 0.5)
                        res_pass[eid] = bool(ex["ep_phys_pass"][k_i].item() > 0.5)
                        res_unl[eid] = bool(ex["ep_unlocked"][k_i].item() > 0.5)
                        res_pen[eid] = ex["ep_max_pen_mm"][k_i]
                        res_self[eid] = ex["ep_max_self_n"][k_i]
                        res_bolt[eid] = ex["ep_max_bolt"][k_i]
                        res_lid[eid] = ex["ep_max_lid"][k_i]
                        res_len[eid] = step + 1
            if finished.all():
                break

    summary = dict(
        dt=dt, substeps=substeps, iterations=iterations, n=n_envs,
        unl_pct=float(res_unl.float().mean().item() * 100),
        sr_pct=float(res_sr.float().mean().item() * 100),
        pass_pct=float(res_pass.float().mean().item() * 100),
        pen_mean=float(res_pen.mean().item()),
        pen_p95=float(torch.quantile(res_pen, 0.95).item()),
        self_mean=float(res_self.mean().item()),
        bolt_mean=float(res_bolt.mean().item()),
        lid_mean=float(res_lid.mean().item()),
        len_mean=float(res_len.float().mean().item()),
    )
    print(
        f"[EVAL] dt={dt} sub={substeps} iter={iterations} (n={n_envs}, det) | "
        f"unl={summary['unl_pct']:.1f}% SR={summary['sr_pct']:.1f}% PASS={summary['pass_pct']:.1f}% | "
        f"pen={summary['pen_mean']:.2f}mm (p95={summary['pen_p95']:.2f}mm) self={summary['self_mean']:.2f}N | "
        f"bolt={summary['bolt_mean']:.1f}mm lid={summary['lid_mean']:.1f}deg len={summary['len_mean']:.1f}steps",
        flush=True,
    )

    best_ep = None
    if record_best:
        pass_ids = torch.nonzero(res_pass, as_tuple=False).squeeze(-1).tolist()
        if pass_ids:
            # Pick passing episode with median length and lowest penetration
            pass_ids.sort(key=lambda i: float(res_pen[i].item()))
            pick = pass_ids[len(pass_ids) // 4]
            L = int(res_len[pick].item())
            poses_ep = np.stack([rec_poses[t][pick] for t in range(L)], axis=0)
            bolt_ep = np.array([rec_bolt[t][pick] for t in range(L)])
            lid_ep = np.array([rec_lid[t][pick] for t in range(L)])
            pen_ep = np.array([rec_pen[t][pick] for t in range(L)])
            self_ep = np.array([rec_self[t][pick] for t in range(L)])
            best_ep = dict(
                env_id=pick, length=L, body_names=body_names,
                poses=poses_ep, bolt=bolt_ep, lid=lid_ep, pen=pen_ep, self_n=self_ep,
                max_pen=float(res_pen[pick].item()), max_self=float(res_self[pick].item()),
            )
    del env
    return summary, best_ep


def render_mp4(ep, out_mp4: Path, tag_label: str):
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

    # Render at 25 fps (50 Hz control -> slow-mo 0.5x so 0.7s maneuver is 1.4s + hold final 15 frames = ~2.2s crystal clear!)
    indices = list(range(T)) + [T - 1] * 20
    frames = []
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
        title = f"Mineral v3 Left | Scene 16 RL V2.2 ({tag_label}) | 0.5x slow-mo | STRICT PASS (max_pen={ep['max_pen']:.2f}mm, max_self={ep['max_self']:.2f}N)"
        foot = f"t={idx*0.02:.2f}s | bolt={bolt[idx]:.1f} mm (>8mm) | lid={lid[idx]:.1f} deg (>=60deg) | step_pen={ep['pen'][idx]:.2f} mm | step_self={ep['self_n'][idx]:.2f} N"
        draw.text((16, 8), title, fill=(20, 24, 31))
        draw.text((16, h + 38), foot, fill=(30, 64, 175))
        frames.append(canvas)

    # Encode via ffmpeg pipe
    w_tot, h_tot = frames[0].size
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w_tot}x{h_tot}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0, f"ffmpeg failed with {proc.returncode}"
    print(f"[VIDEO] Saved {out_mp4} ({len(frames)} frames, {out_mp4.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    s20, ep20 = eval_config(0.001, 20, 10, n_envs=64, seed=20261208, record_best=True)
    s80, ep80 = eval_config(0.00025, 80, 50, n_envs=64, seed=20261208, record_best=True)
    chosen = ep80 if ep80 is not None else ep20
    label = "4000Hz/80sub" if ep80 is not None else "1000Hz/20sub"
    assert chosen is not None, "No passing episode found!"
    render_mp4(chosen, OUT_DIR / "mineral_v3_latch16_v2_2_pass.mp4", label)

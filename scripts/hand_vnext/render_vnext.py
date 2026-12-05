#!/usr/bin/env python3
"""Render Stage 2/3 comparison stills and short motion clips from simulation.

Everything is drawn from live ``PrototypeHand`` state and its display skin;
no image generation models are involved.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from portable_runtime import bootstrap  # noqa: E402

bootstrap()
PKG = ROOT / "outputs/ax50_visualskin_v3_0_0"
sys.path[:0] = [str(PKG), str(PKG / "tools"), str(PKG / "tools/smooth_render")]

from smooth_render import panel  # noqa: E402
from render_core import FONTS, H, W, encode, strip  # noqa: E402

from ax50_hand_vnext import PrototypeHand  # noqa: E402
from ax50_visualskin import asset_path  # noqa: E402

OUT = ROOT / "outputs/hand_vnext_20261205"
RENDER = OUT / "render"
VIDEO = OUT / "video"
CURVES = OUT / "curves"
DIGITS = (2, 3, 4, 5)
FPS = 50
DURATION = 2.0
DT = 0.00025

COLORS = {
    "palm": (0.72, 0.73, 0.76),
    "thumb": (0.33, 0.54, 0.84),
    "2": (0.28, 0.68, 0.43),
    "3": (0.86, 0.66, 0.24),
    "4": (0.64, 0.40, 0.80),
    "5": (0.86, 0.36, 0.36),
}


def basis(v):
    zz = np.asarray(v, float)
    zz /= np.linalg.norm(zz)
    reference = np.array([1.0, 0.0, 0.0]) if abs(zz[2]) > 0.99 else np.array([0.0, 0.0, 1.0])
    xx = np.cross(reference, zz)
    xx /= np.linalg.norm(xx)
    return np.array([xx, -np.cross(zz, xx), zz]).T


def camera(points, v, margin=0.82):
    b = basis(v)
    p = np.asarray(points)
    c = (p.min(0) + p.max(0)) / 2
    d = p - c
    s = min(
        margin * (W / 2) / max(abs(d @ b[:, 0]).max(), 1e-6),
        margin * (H / 2) / max(abs(d @ b[:, 1]).max(), 1e-6),
    )
    return b, s, np.array([W / 2, H / 2, 0.0]) - c @ b * s


def bone_group(name):
    name = str(name)
    if name.startswith("thumb") or name.startswith("link_1_"):
        return "thumb"
    for digit in DIGITS:
        if name.startswith(f"link_{digit}_"):
            return str(digit)
    return "palm"


def skin_parts(side, vertices, faces):
    z = dict(np.load(asset_path(side) / "display_skin.npz"))
    names = [str(x) for x in z["bone_names"]]
    dominant = z["bone_indices"][np.arange(len(z["vertices"])), np.argmax(z["weights"], axis=1)]
    keep = np.array(
        [not (names[b].startswith("diagnostic") or names[b] == "probe") for b in dominant]
    )
    faces = faces[keep[faces].all(axis=1)]
    weights = z["weights"][faces]
    bids = z["bone_indices"][faces]
    score = np.zeros((len(faces), len(names)))
    for k in range(4):
        np.add.at(score, (np.arange(len(faces))[:, None], bids[:, :, k]), weights[:, :, k])
    face_group = [bone_group(names[i]) for i in score.argmax(axis=1)]
    parts = []
    for group in ("palm", "thumb", "2", "3", "4", "5"):
        mask = np.array([g == group for g in face_group])
        if mask.any():
            parts.append((vertices, faces[mask], COLORS[group], group))
    return parts


def posed_vertices(hand):
    skin = hand.visual_skin()
    return skin.update(hand.state.body_q)[0], skin.faces


def build(side, device, **kwargs):
    return PrototypeHand(side=side, device=device, wrist="locked", **kwargs)


def fit_points(hand, vertices):
    hand.reset()
    hand.advance(0.05)
    rest, _ = posed_vertices(hand)
    return rest


def render_compare(side, device):
    variants = [
        ("Baseline", build(side, device)),
        ("Stage 2 lateral axes (rest)", build(side, device, mcp_lateral=True)),
        ("Stage 3 +10% radius", build(side, device, finger_radius_scale=1.10)),
    ]
    clouds = []
    for _, hand in variants:
        hand.reset()
        hand.advance(0.05)
        clouds.append(posed_vertices(hand)[0])
    points = np.vstack(clouds)
    views = [
        ("palm", np.array([0.0, 1.0, 0.0])),
        ("dorsal", np.array([0.0, -1.0, 0.0])),
        ("side", np.array([0.0, 0.0, 1.0])),
    ]
    rows = []
    for view_name, direction in views:
        cam = camera(points, direction, margin=0.80)
        images = []
        for (title, hand), cloud in zip(variants, clouds):
            verts, faces = posed_vertices(hand)
            parts = skin_parts(side, verts, faces)
            images.append(panel(parts, cam))
        titles = [t for t, _ in variants]
        footers = [["scale 1.00", "reference"], ["scale 1.00", "4 extra DOFs"], ["scale 1.10", "+10% cross-section"]]
        rows.append(strip(images, titles, footers, f"{side} hand - {view_name} view"))
    combined = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), rows[0].getpixel((0, 0)))
    y = 0
    for row in rows:
        combined.paste(row, (0, y))
        y += row.height
    RENDER.mkdir(parents=True, exist_ok=True)
    path = RENDER / f"compare_{side}.png"
    combined.save(path)
    return path


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def render_video(sides, device):
    sys.path.insert(0, str(ROOT / "scripts/hand_vnext"))
    import common

    hands = {side: common.build(side=side, device=device, wrist="locked", mcp_lateral=True,
                                finger_radius_scale=1.10, coordination="pip_dip") for side in sides}
    views = [("palm", np.array([0.0, 1.0, 0.0])),
             ("side", np.array([0.0, 0.0, 1.0])),
             ("dorsal", np.array([0.0, -1.0, 0.0]))]
    cameras, faces, samples = {}, {}, {}
    for side, hand in hands.items():
        hand.reset()
        hand.advance(0.05)
        rest, faces[side] = posed_vertices(hand)
        cameras[side] = [(name, camera(rest, direction, margin=0.72)) for name, direction in views]
        samples[side] = []
    frames = []
    for chunk in range(1, 101):
        u = (chunk - 1) % 50 / 50
        fraction = u * u * (3 - 2 * u)
        if chunk > 50:
            fraction = 1 - fraction
        for hand in hands.values():
            targets = common.coordinated_targets(hand, fraction)
            samples[str(hand.side)].extend(common.run_and_record(hand, targets, duration=0.02, dt=DT, chunk=0.02))
        t = chunk * 0.02
        row = []
        for side, hand in hands.items():
            verts, _ = posed_vertices(hand)
            parts = skin_parts(side, verts, faces[side])
            row.extend(panel(parts, cam) for _, cam in cameras[side])
        frames.append(strip(row, [f"{side} {name}" for side in sides for name, _ in views],
                            [["palm", "side", "dorsal"] for _ in sides],
                            f"Final +10% coordinated fan/flex/return - t={t:.2f}s"))
    VIDEO.mkdir(parents=True, exist_ok=True)
    path = VIDEO / "final_combined_lr.mp4"
    encode(path, FPS, frames)
    records = {side: rows for side, rows in samples.items()}
    physics = {side: dict(physics_dt_s=DT, physics_substeps=len(rows) * 80,
                          substep_contact_maxima=common.collision_peaks(rows)) for side, rows in samples.items()}
    (VIDEO / "final_combined_lr.json").write_text(json.dumps(
        dict(sides=sides, radius_scale=1.10, synchronized=True, fps=FPS, duration=DURATION,
             normal_speed=True, frames=len(frames), physics=physics, records=records)) + "\n")
    return path, samples


def plot_curves(side, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["digit_2_abduct", "digit_2_flex_2", "digit_2_flex_3"]
    q = np.array([r["q"] for r in records])
    target = np.array([r["target"] for r in records])
    t = np.array([r["time_s"] for r in records])
    force = np.array([r["contacts"]["external_contact_force_N"] for r in records])
    pen = np.array([r["contacts"]["max_penetration_m"] for r in records])
    self_count = np.array([r["contacts"]["self_contact_count"] for r in records])

    hand = PrototypeHand(
        side=side, device="cpu", wrist="locked", coordination="pip_dip",
        pip_dip_ratio=0.65, mcp_lateral=True, finger_radius_scale=1.10,
    )
    idx = {name: hand.action_names.index(name) for name in names}
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for name in names:
        i = idx[name]
        axes[0].plot(t, target[:, i], "--", label=f"{name} target")
        axes[0].plot(t, q[:, i], label=f"{name} actual")
    axes[0].set_ylabel("joint angle [rad]")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(alpha=0.3)
    axes[1].plot(t, force, label="external contact force [N]")
    axes[1].plot(t, pen * 1000.0, label="max penetration [mm]")
    axes[1].plot(t, self_count, label="self contact count")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("force [N] / penetration [mm] / count")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"{side} hand - Stage 1+2+3 prototype motion")
    fig.tight_layout()
    CURVES.mkdir(parents=True, exist_ok=True)
    path = CURVES / f"{side}_angles_contacts.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--side", choices=["left", "right", "both"], default="both")
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-video", action="store_true")
    a = p.parse_args()
    sides = ["left", "right"] if a.side == "both" else [a.side]
    for side in sides:
        still = render_compare(side, a.device)
        print("still", still, flush=True)
    if not a.skip_video:
        if len(sides) != 2:
            raise ValueError("final synchronized video requires --side both")
        video, records = render_video(sides, a.device)
        for side in sides:
            curve = plot_curves(side, records[side])
            print("video", video, "curve", curve, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

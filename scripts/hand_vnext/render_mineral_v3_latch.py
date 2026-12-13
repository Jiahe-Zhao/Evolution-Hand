#!/usr/bin/env python3
"""Render the mineral-v3 latch-16 trials with the actual model skin.

Reads ``{side}_hand_{variant}.npz/.csv/_result.json/_contacts.json`` from the
mineral-v3 latch output directory.  The baseline variant uses the baseline
``VisualSkin``; the mineral variant rebuilds the same ``PrototypeHand`` used by
the trial and renders its ``visual_skin()`` surface.  Saved body names, never
positions, map the recorded body poses onto the skin.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from portable_runtime import bootstrap  # noqa: E402

bootstrap()

PKG = ROOT / "outputs/ax50_visualskin_v3_0_0"
sys.path[:0] = [str(PKG), str(PKG / "tools")]
import ax50_visualskin  # noqa: F401,E402
from ax50_visualskin.visual import VisualSkin  # noqa: E402
from smooth_render import panel  # noqa: E402

import mujoco as mj  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ax50_hand_vnext import PrototypeHand  # noqa: E402

OUT = ROOT / "outputs/hand_vnext_20261205/mineral_v3_latch"
DEFAULT_XML = ROOT / "outputs/nov20/ax50_latch16/latch_clean.xml"
VARIANTS = ("baseline", "mineral")
SIDES = ("left", "right")
FPS = 25
HAND_COLOR = (222, 174, 143)


def short(name):
    return str(name).rsplit("/", 1)[-1]


def find_file(directory, tag, kind):
    if kind in ("npz", "csv"):
        candidates = [directory / f"{tag}.{kind}"]
    else:
        candidates = [
            directory / f"{tag}_{kind}.json",
            directory / f"{tag}.{kind}.json",
            directory / f"{tag}{kind}.json",
        ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_trial(directory, side, variant):
    tag = f"{side}_hand_{variant}"
    paths = {
        "npz": find_file(directory, tag, "npz"),
        "csv": find_file(directory, tag, "csv"),
        "result": find_file(directory, tag, "result"),
        "contacts": find_file(directory, tag, "contacts"),
    }
    missing = [kind for kind, path in paths.items() if path is None]
    if missing:
        return tag, None, missing

    z = np.load(paths["npz"])
    time = np.asarray(z["time"], dtype=float).copy()
    poses = np.asarray(z["body_q"], dtype=float).copy()
    if "body_names" in z:
        names = [short(n) for n in z["body_names"]]
    else:
        meta = json.loads(paths["result"].read_text())
        names = [short(n) for n in meta.get("model", {}).get("body_names", [])]
    if not names:
        raise RuntimeError(f"{paths['npz']} has no body_names and result.json has none")
    rows = list(csv.DictReader(paths["csv"].open()))
    meta = json.loads(paths["result"].read_text())
    contacts = json.loads(paths["contacts"].read_text())
    if isinstance(contacts, dict):
        contacts = contacts.get("frames", contacts.get("contacts", []))
    if len(contacts) < len(time):
        contacts = list(contacts) + [[] for _ in range(len(time) - len(contacts))]
    if len(rows) != len(time):
        raise RuntimeError(f"{tag}: csv rows {len(rows)} != npz frames {len(time)}")
    return tag, dict(tag=tag, side=side, variant=variant, time=time, poses=poses,
                     names=names, rows=rows, meta=meta, contacts=contacts,
                     paths=paths), []


def build_skin(side, variant, saved_names):
    if variant == "baseline":
        return VisualSkin(side, saved_names, device="cpu"), list(saved_names), None
    hand = PrototypeHand(
        side=side,
        device="cpu",
        wrist="six_axis",
        finger_profile="anthro_v1",
        mcp_lateral=True,
        coordination="pip_dip",
        collision_surface="mineral_v3",
        self_contact_tactile=True,
    )
    return hand.visual_skin(), list(hand.body_names_all), hand.state.body_q.numpy().copy()


def map_poses(poses, saved_names, target_names, rest=None):
    lookup = {}
    for index, name in enumerate(saved_names):
        lookup.setdefault(name, index)
    mapped = np.zeros((poses.shape[0], len(target_names), 7), dtype=float)
    mapped[..., 3] = 1.0
    for index, name in enumerate(target_names):
        source = lookup.get(name)
        if source is not None:
            mapped[:, index] = poses[:, source]
        elif rest is not None:
            mapped[:, index] = rest[index]
    return mapped


def row_float(row, key, default=np.nan):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def object_xml(meta):
    for key in ("object_xml", "latch_xml", "clean_xml", "xml"):
        value = meta.get(key)
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        if path.is_file():
            return path
    if DEFAULT_XML.is_file():
        return DEFAULT_XML
    raise FileNotFoundError("no latch object XML in result.json and no default clean XML")


def load_object(xml):
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    q_bolt = model.jnt_qposadr[model.joint("slide_bolt").id]
    q_lid = model.jnt_qposadr[model.joint("lid_hinge").id]
    parts = []
    for g in range(model.ngeom):
        name = model.geom(g).name
        if name == "floor":
            continue
        kind = model.geom_type[g]
        size = model.geom_size[g]
        if kind == mj.mjtGeom.mjGEOM_BOX:
            mesh = trimesh.creation.box(extents=size * 2)
            vertices, faces = np.array(mesh.vertices), np.array(mesh.faces)
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            mesh = trimesh.creation.capsule(radius=size[0], height=size[1] * 2, count=[8, 12])
            vertices = np.array(mesh.vertices)
            vertices -= vertices.mean(0)
            faces = np.array(mesh.faces)
        else:
            continue
        color = np.array(model.geom_rgba[g, :3]) * 255.0
        parts.append((g, vertices, faces, color, name))
    return model, data, parts, q_bolt, q_lid


def posed_object(data, parts, q_bolt, q_lid, bolt_mm, lid_deg):
    data.qpos[q_bolt] = bolt_mm / 1000.0
    data.qpos[q_lid] = np.deg2rad(lid_deg)
    mj.mj_kinematics(data.model, data)
    meshes = []
    for g, vertices, faces, color, name in parts:
        rotation = data.geom_xmat[g].reshape(3, 3)
        meshes.append((vertices @ rotation.T + data.geom_xpos[g], faces, color, name))
    return meshes


def basis(view):
    zz = np.asarray(view, dtype=float)
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    return np.array([xx, -np.cross(zz, xx), zz]).T


def fit_camera(points, view):
    b = basis(view)
    projected = np.asarray(points) @ b
    lo, hi = projected.min(0), projected.max(0)
    center = (lo + hi) / 2
    scale = min(510 / max(hi[0] - lo[0], 1e-6), 350 / max(hi[1] - lo[1], 1e-6))
    return b, scale, np.array([300.0, 224.0, 0.0]) - center * scale


def contact_arrow(event):
    if isinstance(event, dict):
        if event.get("hand") == "mechanism":
            return None
        point = event.get("point", event.get("point_m"))
        force = event.get("force_on_hand", event.get("force"))
    elif isinstance(event, (list, tuple)) and len(event) >= 6:
        if len(event) >= 7 and int(event[6]) >= 3:
            return None
        point, force = event[:3], event[3:6]
    else:
        return None
    if point is None or force is None:
        return None
    point, force = np.asarray(point, dtype=float), np.asarray(force, dtype=float)
    if point.shape != (3,) or force.shape != (3,) or not (np.isfinite(point).all() and np.isfinite(force).all()):
        return None
    return point, force


def status_text(meta):
    if "passed" not in meta:
        return "status unknown"
    if meta["passed"]:
        return "PASS"
    stop = meta.get("stop")
    return f"NOT PASSED ({stop})" if stop else "NOT PASSED"


def render_trial(trial, directory):
    tag, side, variant = trial["tag"], trial["side"], trial["variant"]
    time, poses, rows = trial["time"], trial["poses"], trial["rows"]
    meta, contacts = trial["meta"], trial["contacts"]

    skin, target_names, rest = build_skin(side, variant, trial["names"])
    poses = map_poses(poses, trial["names"], target_names, rest)
    model, data, parts, q_bolt, q_lid = load_object(object_xml(meta))

    bolt = np.array([row_float(r, "bolt_mm") for r in rows])
    lid = np.array([row_float(r, "lid_deg") for r in rows])
    bolt = np.nan_to_num(bolt)
    lid = np.nan_to_num(lid)

    all_points, object_points = [], []
    for at in np.linspace(0, len(time) - 1, min(24, len(time)), dtype=int):
        obj = posed_object(data, parts, q_bolt, q_lid, bolt[at], lid[at])
        points = np.concatenate([vertices for vertices, _, _, _ in obj])
        object_points.append(points)
        all_points.append(points)
        all_points.append(skin.update(poses[at])[0])
    cam_left = fit_camera(np.concatenate(all_points), [0.55, -0.75, 0.45])
    cam_right = fit_camera(np.concatenate(object_points), [0.65, 0.65, 0.45])

    dt = np.median(np.diff(time)) if len(time) > 1 else 0.04
    stride = max(1, int(round(0.04 / max(dt, 1e-9))))
    ids = np.unique(np.r_[np.arange(0, len(time), stride), len(time) - 1])
    ids = [i for i in ids if np.isfinite(poses[i]).all()]

    def render_frame(i):
        obj = posed_object(data, parts, q_bolt, q_lid, bolt[i], lid[i])
        vertices, faces = skin.update(poses[i])
        hand = [(vertices, faces, ((202,207,210) if variant == "mineral" else HAND_COLOR), f"{variant} skin")]
        left = panel(hand + obj, cam_left)
        right = panel(obj, cam_right)
        image = Image.fromarray(np.hstack([left, right]))
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, 1200, 26], fill=(22, 30, 34))
        draw.text((10, 6), f"{tag} | {variant} | 1x | t={time[i]:.2f}s | {status_text(meta)}", fill="white")
        draw.text((610, 6), f"Mechanism | bolt={bolt[i]:.1f}mm | lid={lid[i]:.1f}deg", fill="white")
        for event in contacts[i] if i < len(contacts) else []:
            arrow = contact_arrow(event)
            if arrow is None:
                continue
            point, force = arrow
            xy = point @ cam_left[0] * cam_left[1] + cam_left[2]
            draw.ellipse((xy[0] - 3, xy[1] - 3, xy[0] + 3, xy[1] + 3), fill=(255, 50, 20))
            end = (point + 0.006 * force) @ cam_left[0] * cam_left[1] + cam_left[2]
            draw.line((xy[0], xy[1], end[0], end[1]), fill=(255, 50, 20), width=2)
        return np.asarray(image)

    frames = [render_frame(i) for i in ids]
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frames[-1]).save(directory / f"{tag}_final.png")
    Image.fromarray(frames[len(frames) // 2]).save(directory / f"{tag}_preview.png")
    height, width = frames[0].shape[:2]
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p",
         str(directory / f"{tag}.mp4")],
        input=np.asarray(frames, dtype=np.uint8).tobytes(),
        check=True,
    )
    print(f"RENDERED {directory / (tag + '.mp4')} frames={len(frames)}", flush=True)
    plot_trial(trial, directory)


def plot_trial(trial, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag, time, rows, meta = trial["tag"], trial["time"], trial["rows"], trial["meta"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(time, [row_float(r, "bolt_mm") for r in rows], label="slide_bolt (mm)")
    axes[0].axhline(8.0, color="r", linestyle="--", label="unlock 8 mm")
    axes[0].set_ylabel("Bolt (mm)")
    axes[0].legend()
    axes[1].plot(time, [row_float(r, "lid_deg") for r in rows], label="lid_hinge (deg)")
    axes[1].axhline(60.0, color="g", linestyle="--", label="open 60 deg")
    axes[1].axhline(3.0, color="r", linestyle=":", label="locked tol 3 deg")
    axes[1].set_ylabel("Lid (deg)")
    axes[1].legend()
    for key, label in (("index_bolt_N", "index-bolt N"), ("index_lid_N", "index-lid N"),
                       ("ear_tongue_N", "ear-tongue N")):
        values = [row_float(r, key) for r in rows]
        if np.isfinite(values).any():
            axes[2].plot(time, values, label=label)
    axes[2].set_ylabel("Normal force (N)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    fig.suptitle(f"{tag} | {status_text(meta)}")
    fig.tight_layout()
    fig.savefig(directory / f"{tag}_curves.png", dpi=150)
    plt.close(fig)
    print(f"SAVED {directory / (tag + '_curves.png')}", flush=True)


def comparison_curves(source_dir, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    available = []
    for side in SIDES:
        for variant in VARIANTS:
            tag = f"{side}_hand_{variant}"
            path = find_file(source_dir, tag, "csv")
            if path is not None:
                available.append((side, variant, tag, list(csv.DictReader(path.open()))))
    if not available:
        print("NO CSVs for comparison curves", flush=True)
        return None

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for side, variant, tag, rows in available:
        time = np.array([row_float(r, "time_s") for r in rows])
        style = "-" if side == "left" else "--"
        for key in ("index_bolt_N", "index_lid_N", "ear_tongue_N"):
            values = np.array([row_float(r, key) for r in rows])
            if np.isfinite(values).any():
                axes[0].plot(time, values, style, label=f"{tag} {key}")
        tactile = np.array([row_float(r, "tactile_sum_N") for r in rows])
        if np.isfinite(tactile).any():
            axes[1].plot(time, tactile, style, label=f"{tag} tactile")
        self_peak = np.array([row_float(r, "self_peak_N") for r in rows])
        if np.isfinite(self_peak).any() and np.nanmax(self_peak) > 0:
            axes[1].plot(time, self_peak, ":", label=f"{tag} self-peak")
        depth = np.array([row_float(r, "max_depth_mm") for r in rows])
        if np.isfinite(depth).any():
            axes[2].plot(time, depth, style, label=tag)
    axes[0].set_ylabel("Contact normal force (N)")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].set_ylabel("Tactile sum (N)")
    axes[1].legend(fontsize=7)
    axes[1].axhline(1.0, color="r", linestyle=":", label="self-force gate")
    axes[2].set_ylabel("Max penetration (mm)")
    axes[2].axhline(0.8, color="r", linestyle=":", label="penetration gate")
    axes[2].set_xlabel("Physics time (s)")
    axes[2].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle("Mineral v3 latch-16: baseline vs mineral (actual Newton data)")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "comparison_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"SAVED {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right", "both"], default="both")
    parser.add_argument("--variant", choices=["baseline", "mineral", "both"], default="both")
    parser.add_argument("--input-dir", type=Path, default=OUT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--curves-only", action="store_true")
    parser.add_argument("--comparison-only", action="store_true")
    args = parser.parse_args()

    if args.comparison_only:
        comparison_curves(args.input_dir, args.output_dir)
        return 0

    sides = list(SIDES) if args.side == "both" else [args.side]
    variants = list(VARIANTS) if args.variant == "both" else [args.variant]
    trials = []
    for side in sides:
        for variant in variants:
            tag, trial, missing = load_trial(args.input_dir, side, variant)
            if trial is None:
                print(f"MISSING {tag}: {', '.join(missing)}", flush=True)
                continue
            trials.append(trial)

    for trial in trials:
        if args.curves_only:
            plot_trial(trial, args.output_dir)
        else:
            render_trial(trial, args.output_dir)
    comparison_curves(args.input_dir, args.output_dir)
    return 0 if trials else 1


if __name__ == "__main__":
    raise SystemExit(main())

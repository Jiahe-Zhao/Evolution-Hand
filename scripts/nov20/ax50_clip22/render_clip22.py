"""Render AX50 Scene 22 dual-view video (Left: AX50 full grasp; Right: mechanism view) and curves."""
from pathlib import Path
import csv
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
pkg = ROOT / "outputs/ax50_visualskin_v3_0_0"
sys.path[:0] = [str(pkg), str(pkg / "tools")]
import ax50_visualskin  # noqa: F401
from ax50_visualskin.visual import VisualSkin
from smooth_render import panel

OUT = ROOT / "outputs/nov20/ax50_clip22"
tag = sys.argv[1] if len(sys.argv) > 1 else "hand_a120"
z = np.load(OUT / f"{tag}.npz", allow_pickle=True)
poses = z["body_q"]
times = z["time"]
pull_mm = z["pull_mm"]
L_mm = z["L_mm"]
R_mm = z["R_mm"]
clear_mm = z["clear_mm"]
names = [str(x) for x in z["body_names"]]
skin = VisualSkin("left", names, device="cpu")
soft_tri = z["tri"]
soft_tri = soft_tri[(soft_tri >= 0).all(axis=1) & (soft_tri < z["particles"].shape[1]).all(axis=1)]

# Parse box geoms from clip_clean.xml (world, plug, ear0, ear1)
tree = ET.parse(OUT / "clip_clean.xml")
world = tree.getroot().find("worldbody")

def parse_boxes(elem):
    out = []
    for g in elem.findall("geom"):
        if g.get("type") != "box" or g.get("name") == "floor":
            continue
        pos = np.fromstring(g.get("pos", "0 0 0"), sep=" ")
        sz = np.fromstring(g.get("size", "0.01 0.01 0.01"), sep=" ")
        rgba = np.fromstring(g.get("rgba", "0.5 0.5 0.5 1"), sep=" ")
        rgb = [int(round(c * 255)) for c in rgba[:3]]
        box = trimesh.creation.box(extents=2.0 * sz)
        v = np.array(box.vertices) + pos
        f = np.array(box.faces)
        out.append((g.get("name", ""), v, f, rgb))
    return out

world_boxes = parse_boxes(world)
plug_el = next(b for b in world.findall("body") if b.get("name") == "plug")
plug_boxes = parse_boxes(plug_el)
ear0_boxes = parse_boxes(next(b for b in plug_el.findall("body") if b.get("name") == "ear0"))
ear1_boxes = parse_boxes(next(b for b in plug_el.findall("body") if b.get("name") == "ear1"))

i_plug = names.index("plug")
i_ear0 = names.index("ear0")
i_ear1 = names.index("ear1")

def xform(boxes, bq_row):
    p = bq_row[:3]
    rm = R.from_quat(bq_row[3:]).as_matrix()
    return [(v @ rm.T + p, f, rgb, nm) for nm, v, f, rgb in boxes]

def camera(aim, view, scale, w=600, h=448):
    zz = np.asarray(view, dtype=float)
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    b = np.array([xx, -np.cross(zz, xx), zz]).T
    return b, scale, np.array([w / 2.0, h / 2.0, 0.0]) - np.asarray(aim) @ b * scale

AIM = [-0.082, 0.019, 0.068]
cam_full = camera(AIM, [0.85, -0.55, 0.35], 2500)
cam_mech = camera([-0.085, 0.019, 0.062], [0.98, -0.10, 0.15], 3200)

frames = []
for i in range(0, len(times), 2):
    if not np.isfinite(poses[i]).all():
        continue
    v_skin, f_skin = skin.update(poses[i])
    obj_meshes = (
        [(v, f, rgb, nm) for nm, v, f, rgb in world_boxes]
        + xform(plug_boxes, poses[i, i_plug])
        + xform(ear0_boxes, poses[i, i_ear0])
        + xform(ear1_boxes, poses[i, i_ear1])
    )
    # Hide front socket walls in mechanism view so undercut hooks & catches are clearly visible
    mech_meshes = [m for m in obj_meshes if not m[3].startswith(("guideX", "wall"))]
    full_meshes = [
        (v_skin, f_skin, [222, 174, 143], "AX50 skin"),
        (z["particles"][i], soft_tri, [235, 187, 156], "AX50 soft"),
    ] + obj_meshes
    left = np.asarray(panel(full_meshes, cam_full))
    right = np.asarray(panel(mech_meshes, cam_mech))
    im = Image.fromarray(np.hstack([left, right]))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 1200, 26], fill=(22, 30, 34))
    dr.text((10, 6), f"AX50 Full View | 22 {tag} | t={times[i]:.2f}s | pull={pull_mm[i]:.1f}mm | clr={clear_mm[i]:+.1f}mm", fill="white")
    dr.text((610, 6), f"Mechanism View (hand hidden) | L={L_mm[i]:.2f}mm (orange) | R={R_mm[i]:.2f}mm (green)", fill="white")
    frames.append(np.asarray(im))

h_img, w_img = frames[0].shape[:2]
subprocess.run(
    ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_img}x{h_img}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", str(OUT / f"{tag}.mp4")],
    input=np.asarray(frames, dtype=np.uint8).tobytes(),
    check=True,
)
print(f"RENDERED {tag}.mp4 frames={len(frames)}", flush=True)

# Plot 3-panel curves
with (OUT / f"{tag}_trace.csv").open() as f:
    rows = list(csv.DictReader(f))
tt = np.array([float(r["time_s"]) for r in rows])
lth = np.array([float(r["Lthumb_N"]) for r in rows])
rix = np.array([float(r["Rindex_N"]) for r in rows])
oth = np.array([float(r["Lindex_N"]) + float(r["Lother_N"]) + float(r["Rthumb_N"]) + float(r["Rother_N"]) for r in rows])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(8.5, 6.8), sharex=True)
ax[0].plot(tt, L_mm, label="Left ear (thumb)", c="#c16c15")
ax[0].plot(tt, R_mm, label="Right ear (index)", c="#197d60")
ax[0].axhline(2.05, ls=":", c=".45", label="2.05 mm clear")
ax[0].set_ylabel("Ear travel (mm)"); ax[0].legend(ncol=3, fontsize=8); ax[0].grid(alpha=0.2)
ax[1].plot(tt, pull_mm, label="Plug axial pull (mm)", c="#205f83")
ax[1].plot(tt, clear_mm, label="Shank mouth clearance (mm)", c="#7a3e9d", ls="--")
ax[1].axhline(15.0, ls=":", c=".45")
ax[1].axhline(0.0, ls=":", c=".65")
ax[1].set_ylabel("Position (mm)"); ax[1].legend(ncol=2, fontsize=8); ax[1].grid(alpha=0.2)
ax[2].plot(tt, lth, label="L ear <- thumb (N)", c="#c16c15")
ax[2].plot(tt, rix, label="R ear <- index (N)", c="#197d60")
ax[2].plot(tt, oth, label="Wrong-finger (N)", c="#b33939", ls="--")
ax[2].set_ylabel("Force (N)"); ax[2].set_xlabel("Time (s)"); ax[2].legend(ncol=3, fontsize=8); ax[2].grid(alpha=0.2)
plt.tight_layout()
plt.savefig(OUT / f"{tag}_curves.png", dpi=150)
print(f"SAVED {tag}_curves.png", flush=True)

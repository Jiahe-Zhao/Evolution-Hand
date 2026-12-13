"""Render AX50 Scene 11 dual-view video (Left: AX50 full grasp; Right: close-up slot view) and curves."""
from pathlib import Path
import csv
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
pkg = ROOT / "outputs/ax50_visualskin_v3_0_0"
sys.path[:0] = [str(pkg), str(pkg / "tools")]
import ax50_visualskin  # noqa: F401
from ax50_visualskin.visual import VisualSkin
from smooth_render import panel

OUT = ROOT / "outputs/nov20/ax50_inlay11"
tag = sys.argv[1] if len(sys.argv) > 1 else "inlay_v10_p68"
z = np.load(OUT / f"{tag}.npz", allow_pickle=True)
poses = z["body_q"]
times = z["time"]
ang_deg = z["ang_deg"]
depth_mm = z["depth_mm"]
xy_err_mm = z["xy_err_mm"]
names = [str(x) for x in z["body_names"]]
skin = VisualSkin("left", names, device="cpu")
soft_tri = z["tri"]
soft_tri = soft_tri[(soft_tri >= 0).all(axis=1) & (soft_tri < z["particles"].shape[1]).all(axis=1)]

# Load static & dynamic meshes from inlay_clean.xml via MuJoCo
m = mj.MjModel.from_xml_path(str(OUT / "inlay_clean.xml"))
d = mj.MjData(m)
mj.mj_forward(m, d)

world_meshes = []
item_meshes = []
i_item_mj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "item")

for gi in range(m.ngeom):
    gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f"g{gi}"
    if gname == "floor":
        continue
    b_id = m.geom_bodyid[gi]
    rgba = m.geom_rgba[gi]
    rgb = [int(round(c * 255)) for c in rgba[:3]]
    gtype = m.geom_type[gi]
    if gtype == mj.mjtGeom.mjGEOM_BOX:
        box = trimesh.creation.box(extents=2.0 * m.geom_size[gi])
        v0, f0 = np.array(box.vertices), np.array(box.faces)
    elif gtype == mj.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[gi]
        v0 = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
        f0 = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]].copy()
    else:
        continue
    if b_id == i_item_mj:
        # local to item body
        lp = m.geom_pos[gi]
        lq = m.geom_quat[gi]  # wxyz
        rm = R.from_quat([lq[1], lq[2], lq[3], lq[0]]).as_matrix()
        item_meshes.append((v0 @ rm.T + lp, f0, rgb, gname))
    else:
        # world fixed geom
        wp = d.geom_xpos[gi]
        wr = d.geom_xmat[gi].reshape(3, 3)
        world_meshes.append((v0 @ wr.T + wp, f0, rgb, gname))

i_it = names.index("item")

def camera(aim, view, scale, w=600, h=448):
    zz = np.asarray(view, dtype=float)
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    b = np.array([xx, -np.cross(zz, xx), zz]).T
    return b, scale, np.array([w / 2.0, h / 2.0, 0.0]) - np.asarray(aim) @ b * scale

cam_full = camera([-0.098, 0.018, 0.036], [0.55, -0.75, 0.55], 3000)
cam_slot = camera([-0.102, 0.030, 0.028], [0.25, -0.60, 0.80], 5500)

frames = []
for i in range(0, len(times), 2):
    if not np.isfinite(poses[i]).all():
        continue
    v_skin, f_skin = skin.update(poses[i])
    ip = poses[i, i_it, :3]
    irm = R.from_quat(poses[i, i_it, 3:]).as_matrix()
    it_m = [(v @ irm.T + ip, f, rgb, nm) for v, f, rgb, nm in item_meshes]
    full_m = [
        (v_skin, f_skin, [222, 174, 143], "AX50 skin"),
        (z["particles"][i], soft_tri, [235, 187, 156], "AX50 soft"),
    ] + world_meshes + it_m
    slot_m = world_meshes + it_m
    left = np.asarray(panel(full_m, cam_full))
    right = np.asarray(panel(slot_m, cam_slot))
    im = Image.fromarray(np.hstack([left, right]))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 1200, 26], fill=(22, 30, 34))
    dr.text((10, 6), f"AX50 Full View | 11 {tag} | t={times[i]:.2f}s | ang={ang_deg[i]:.1f}deg", fill="white")
    dr.text((610, 6), f"Slot Close-Up (hand hidden) | depth={depth_mm[i]:+.2f}mm | xy_err={xy_err_mm[i]:.2f}mm", fill="white")
    frames.append(np.asarray(im))

h_img, w_img = frames[0].shape[:2]
subprocess.run(
    ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_img}x{h_img}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", str(OUT / f"{tag}.mp4")],
    input=np.asarray(frames, dtype=np.uint8).tobytes(),
    check=True,
)
print(f"RENDERED {tag}.mp4 frames={len(frames)}", flush=True)

with (OUT / f"{tag}_trace.csv").open() as f:
    rows = list(csv.DictReader(f))
tt = np.array([float(r["time_s"]) for r in rows])
th = np.array([float(r["thumb_N"]) for r in rows])
ix = np.array([float(r["index_N"]) for r in rows])
zm = np.array([float(r["z_mm"]) for r in rows])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(8.5, 6.8), sharex=True)
ax[0].plot(tt, zm, label="Flake z (mm)", c="#205f83")
ax[0].plot(tt, depth_mm, label="Slot depth (mm)", c="#197d60")
ax[0].axhline(4.8, ls=":", c="#197d60", label="4.8 mm depth target")
ax[0].axhline(41.4, ls="--", c="#205f83", label="41.4 mm lift target")
ax[0].set_ylabel("Height / Depth (mm)"); ax[0].legend(ncol=2, fontsize=8); ax[0].grid(alpha=0.2)
ax[1].plot(tt, ang_deg, label="Orientation error (deg)", c="#c16c15")
ax[1].plot(tt, xy_err_mm, label="Horizontal center error (mm)", c="#7a3e9d")
ax[1].axhline(10.0, ls=":", c="#c16c15")
ax[1].axhline(2.0, ls=":", c="#7a3e9d")
ax[1].set_ylabel("Error (deg / mm)"); ax[1].legend(ncol=2, fontsize=8); ax[1].grid(alpha=0.2)
ax[2].plot(tt, th, label="thumb_distal (N)", c="#c16c15")
ax[2].plot(tt, ix, label="index_distal (N)", c="#197d60")
ax[2].set_ylabel("Contact (N)"); ax[2].set_xlabel("Time (s)"); ax[2].legend(ncol=2, fontsize=8); ax[2].grid(alpha=0.2)
plt.tight_layout()
plt.savefig(OUT / f"{tag}_curves.png", dpi=150)
print(f"SAVED {tag}_curves.png", flush=True)

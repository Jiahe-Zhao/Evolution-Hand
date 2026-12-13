"""Render AX50 rigid-tactile Scene 10 dual-view video (Left: AX50 full view; Right: bore close-up) and curves."""
from pathlib import Path
import csv
import subprocess
import sys
import numpy as np
import mujoco as mj
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
pkg = ROOT / 'outputs/ax50_visualskin_v3_0_0'
sys.path[:0] = [str(pkg), str(pkg / 'tools')]
import ax50_visualskin  # noqa: F401
from ax50_visualskin.visual import VisualSkin
from smooth_render import panel

OUT = ROOT / 'outputs/nov20/ax50_bead10'
tag = sys.argv[1] if len(sys.argv) > 1 else 'bead_hand'

z = np.load(OUT / f'{tag}_traj.npz', allow_pickle=True)
poses = z['body_q']  # (T, 31, 7)
names = [str(x) for x in z['body_names']]
rows = list(csv.DictReader((OUT / f'{tag}.csv').open()))
ib = poses.shape[1] - 1
skin = VisualSkin('left', names, device='cpu')

# Load static & bead meshes from bead_clean.xml
m = mj.MjModel.from_xml_path(str(OUT / 'bead_clean.xml'))
d = mj.MjData(m)
mj.mj_forward(m, d)

world_meshes = []
bead_meshes = []
i_bead_mj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'bead')

for gi in range(m.ngeom):
    gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f'g{gi}'
    if gname == 'floor':
        continue
    b_id = m.geom_bodyid[gi]
    rgba = m.geom_rgba[gi]
    rgb = [int(round(c * 255)) for c in rgba[:3]]
    gtype = m.geom_type[gi]
    if gtype == mj.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2.0 * m.geom_size[gi])
        v0, f0 = np.array(mesh.vertices), np.array(mesh.faces)
    elif gtype == mj.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=float(m.geom_size[gi][0]), height=2.0 * float(m.geom_size[gi][1]), sections=24)
        v0, f0 = np.array(mesh.vertices), np.array(mesh.faces)
    elif gtype == mj.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=float(m.geom_size[gi][0]), height=2.0 * float(m.geom_size[gi][1]))
        v0, f0 = np.array(mesh.vertices), np.array(mesh.faces)
    elif gtype == mj.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[gi]
        v0 = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
        f0 = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]].copy()
    else:
        continue
    if b_id == i_bead_mj:
        lp = m.geom_pos[gi]
        lq = m.geom_quat[gi]  # wxyz
        rm = R.from_quat([lq[1], lq[2], lq[3], lq[0]]).as_matrix()
        bead_meshes.append((v0 @ rm.T + lp, f0, rgb, gname))
    else:
        gp = d.geom_xpos[gi]
        gr = d.geom_xmat[gi].reshape(3, 3)
        world_meshes.append((v0 @ gr.T + gp, f0, rgb, gname))

def camera(aim, view, scale, w=600, h=448):
    zz = np.asarray(view, dtype=float)
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    b = np.array([xx, -np.cross(zz, xx), zz]).T
    return b, scale, np.array([w / 2.0, h / 2.0, 0.0]) - np.asarray(aim) @ b * scale

cam_full = camera([-0.092, 0.018, 0.048], [-0.45, -0.80, 0.48], 2600)
cam_bore = camera([-0.102, 0.032, 0.030], [0.35, -0.65, 0.70], 6200)

frames = []
for i in range(0, len(rows), 2):
    r = rows[i]
    bq = poses[i]
    bp = bq[ib]
    br = R.from_quat(bp[3:]).as_matrix()
    cur_bead = [(v0 @ br.T + bp[:3], f0, rgb, nm) for (v0, f0, rgb, nm) in bead_meshes]
    v_skin, f_skin = skin.update(bq[:len(names)])
    full_m = [(v_skin, f_skin, [222, 174, 143], 'AX50 skin')] + world_meshes + cur_bead
    bore_m = world_meshes + cur_bead

    left = np.asarray(panel(full_m, cam_full))
    right = np.asarray(panel(bore_m, cam_bore))
    im = Image.fromarray(np.hstack([left, right]))
    dr = ImageDraw.Draw(im)
    t_s = float(r['time_s'])
    dr.rectangle([0, 0, 1200, 28], fill=(22, 30, 34))
    dr.text((10, 7), f'AX50 RigidTactile | 10 {tag} | t={t_s:.2f}s | {r["phase"]:8s} | lift={float(r["lift_mm"]):+.1f}mm', fill='white')
    dr.text((610, 7), f'Bore Close-Up | depth={float(r["depth_mm"]):.2f}mm | gap={float(r["gap_mm"]):+.2f}mm | tilt={float(r["tilt_deg"]):.1f}deg | F=({float(r["thumb_N"]):.2f},{float(r["index_N"]):.2f})N', fill='white')
    frames.append(np.asarray(im))

h_img, w_img = frames[0].shape[:2]
video_path = OUT / f'{tag}.mp4'
subprocess.run(
    ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w_img}x{h_img}', '-r', '25', '-i', '-', '-pix_fmt', 'yuv420p', str(video_path)],
    input=np.asarray(frames, dtype=np.uint8).tobytes(),
    check=True,
)
print(f'RENDERED {video_path} frames={len(frames)}', flush=True)

# Plot 4-panel verification curves
ts = [float(r['time_s']) for r in rows]
lifts = [float(r['lift_mm']) for r in rows]
depths = [float(r['depth_mm']) for r in rows]
gaps = [float(r['gap_mm']) if float(r['gap_mm']) > -5 else np.nan for r in rows]
tilts = [float(r['tilt_deg']) for r in rows]
f_th = [float(r['thumb_N']) for r in rows]
f_ix = [float(r['index_N']) for r in rows]
f_ot = [float(r['other_N']) for r in rows]
f_rd = [float(r['rod_N']) for r in rows]

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
fig.suptitle(f'Scene 10 Bone Bead Threading (AX50 RigidTactile | {tag})', fontsize=13, fontweight='bold')

ax = axes[0, 0]
ax.plot(ts, lifts, lw=2, color='#1f77b4', label='Bead Lift (mm)')
ax.axhline(10.0, ls='--', color='#d62728', lw=1.2, label='10 mm Lift Threshold')
ax.set_ylabel('Lift (mm)'); ax.set_title('Vertical Lift Trajectory'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(ts, depths, lw=2, color='#2ca02c', label='Threading Depth (mm)')
ax.axhline(10.0, ls='--', color='#d62728', lw=1.2, label='10 mm Depth Threshold')
ax.set_ylabel('Depth (mm)'); ax.set_title('Axial Threading Depth'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(ts, tilts, lw=2, color='#ff7f0e', label='Bead Axis Tilt (deg)')
ax.plot(ts, gaps, lw=1.8, color='#9467bd', label='Conservative Bore Wall Gap (mm)')
ax.axhline(0.0, ls=':', color='black', lw=1.0)
ax.set_xlabel('Time (s)'); ax.set_ylabel('deg / mm'); ax.set_title('Bead Tilt & Bore Wall Clearance'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot(ts, f_th, lw=1.8, color='#1f77b4', label='Thumb (link_1_2) N')
ax.plot(ts, f_ix, lw=1.8, color='#2ca02c', label='Index (link_2_3) N')
ax.plot(ts, f_ot, lw=1.5, color='#d62728', ls='--', label='Other Hand N')
ax.plot(ts, f_rd, lw=1.5, color='#8c564b', ls=':', label='Rod Contact N')
ax.set_xlabel('Time (s)'); ax.set_ylabel('Force (N)'); ax.set_title('Contact Forces'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

fig.tight_layout()
curve_path = OUT / f'{tag}_curves.png'
fig.savefig(curve_path, dpi=150)
print(f'SAVED {curve_path}', flush=True)

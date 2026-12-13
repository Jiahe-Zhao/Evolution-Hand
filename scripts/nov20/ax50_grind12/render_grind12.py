"""Render AX50 RigidTactile Scene 12 dual-view video (Left: AX50 overhead view; Right: stone-bed close-up) and curves."""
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

OUT = ROOT / 'outputs/nov20/ax50_grind12'
tag = sys.argv[1] if len(sys.argv) > 1 else 'grind_v1'

z = np.load(OUT / f'{tag}_traj.npz', allow_pickle=True)
poses = z['body_q']  # (T, N_bodies, 7)
names = [str(x) for x in z['body_names']]
ts_idx = z['ts_idx']
rows = list(csv.DictReader((OUT / f'{tag}.csv').open()))
i_stone = poses.shape[1] - 1
skin = VisualSkin('left', names, device='cpu')

m = mj.MjModel.from_xml_path(str(OUT / 'grind_clean.xml'))
d = mj.MjData(m)
mj.mj_forward(m, d)

world_meshes = []
stone_meshes = []
i_stone_mj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'stone')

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
    elif gtype == mj.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        v0 = np.array(mesh.vertices) * m.geom_size[gi]
        f0 = np.array(mesh.faces)
    elif gtype == mj.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=float(m.geom_size[gi][0]), height=2.0 * float(m.geom_size[gi][1]), sections=24)
        v0, f0 = np.array(mesh.vertices), np.array(mesh.faces)
    else:
        continue
    if b_id == i_stone_mj:
        lp = m.geom_pos[gi]
        lq = m.geom_quat[gi]  # wxyz
        rm = R.from_quat([lq[1], lq[2], lq[3], lq[0]]).as_matrix()
        stone_meshes.append((v0 @ rm.T + lp, f0, rgb, gname))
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

cam_full = camera([-0.062, 0.003, 0.048], [-0.38, -0.82, 0.45], 2100)
cam_bed = camera([-0.062, 0.003, 0.022], [0.05, -0.95, 0.30], 2900)

frames = []
# Stride 3 (~33.3 Hz -> 30 fps near real-time)
for i in range(0, len(rows), 3):
    r = rows[i]
    bq = poses[i]
    sp = bq[i_stone]
    sr = R.from_quat(sp[3:]).as_matrix()
    cur_stone = [(v0 @ sr.T + sp[:3], f0, rgb, nm) for (v0, f0, rgb, nm) in stone_meshes]
    v_skin, f_skin = skin.update(bq[:len(names)])
    full_m = [(v_skin, f_skin, [222, 174, 143], 'AX50 skin')] + world_meshes + cur_stone
    bed_m = world_meshes + cur_stone

    left = np.asarray(panel(full_m, cam_full))
    right = np.asarray(panel(bed_m, cam_bed))
    im = Image.fromarray(np.hstack([left, right]))
    dr = ImageDraw.Draw(im)
    t_s = float(r['time_s'])
    dr.rectangle([0, 0, 1200, 28], fill=(22, 30, 34))
    dr.text((10, 7), f'AX50 RigidTactile | 12 {tag} | t={t_s:.2f}s | {r["phase"]:8s} | x={float(r["stone_x_mm"]):+.1f}mm', fill='white')
    dr.text((610, 7), f'Bed Close-Up | Fn={float(r["normal_N"]):.2f}N ({float(r["fore_N"]):.2f}/{float(r["aft_N"]):.2f}) | hull={float(r["hull_mm2"]):.0f}mm2 | tilt={float(r["tilt_deg"]):.2f}deg | ok={r["eligible"]}', fill='white')
    frames.append(np.asarray(im))

h_img, w_img = frames[0].shape[:2]
video_path = OUT / f'{tag}.mp4'
subprocess.run(
    ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w_img}x{h_img}', '-r', '30', '-i', '-', '-pix_fmt', 'yuv420p', str(video_path)],
    input=np.asarray(frames, dtype=np.uint8).tobytes(),
    check=True,
)
print(f'RENDERED {video_path} frames={len(frames)}', flush=True)

# Plot 4-panel verification curves
ts = np.array([float(r['time_s']) for r in rows])
sx = np.array([float(r['stone_x_mm']) for r in rows])
fn = np.array([float(r['normal_N']) for r in rows])
fore = np.array([float(r['fore_N']) for r in rows])
aft = np.array([float(r['aft_N']) for r in rows])
hull = np.array([float(r['hull_mm2']) for r in rows])
tilt = np.array([float(r['tilt_deg']) for r in rows])
vx = np.array([float(r['vx_mm_s']) for r in rows])
tfx = np.array([float(r['tan_fx']) for r in rows])
f_th = np.array([float(r['thumb_N']) for r in rows])
f_lg = np.array([float(r['long_N']) for r in rows])

fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), sharex=True)
fig.suptitle(f'Scene 12 Reciprocating Grinding (AX50 RigidTactile | {tag})', fontsize=13, fontweight='bold')

ax = axes[0, 0]
ax.plot(ts, sx, lw=2, color='#1f77b4', label='Stone X (mm)')
for k in ts_idx[1:-1]:
    ax.axvline(ts[k], ls=':', color='#d62728', alpha=0.6)
ax.set_ylabel('X (mm)'); ax.set_title('Reciprocating Stroke Trajectory (3 Cycles / 6 Strokes)'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(ts, fn, lw=2, color='#2ca02c', label='Total Bed Normal N')
ax.plot(ts, fore, lw=1.3, color='#1f77b4', alpha=0.8, label='Fore Half N')
ax.plot(ts, aft, lw=1.3, color='#ff7f0e', alpha=0.8, label='Aft Half N')
ax.axhline(0.5, ls='--', color='#d62728', lw=1.0, label='[0.5, 5.0] N Window')
ax.axhline(5.0, ls='--', color='#d62728', lw=1.0)
ax.set_ylabel('Force (N)'); ax.set_title('Stone-Bed Normal Load & Fore/Aft Split'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(ts, tilt, lw=1.8, color='#ff7f0e', label='Stone Tilt (deg)')
ax2 = ax.twinx()
ax2.plot(ts, hull, lw=1.5, color='#9467bd', alpha=0.8, label='Contact Hull (mm2)')
ax.set_xlabel('Time (s)'); ax.set_ylabel('Tilt (deg)', color='#ff7f0e'); ax2.set_ylabel('Hull (mm2)', color='#9467bd')
ax.set_title('Flatness (Tilt) & Support Hull Area'); ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(ts, tfx, lw=1.8, color='#8c564b', label='Bed Tangential Fx on Stone (N)')
ax.plot(ts, vx / 100.0, lw=1.4, color='#17becf', ls='--', label='Stone Vx (x0.1 m/s)')
ax.axhline(0.0, ls=':', color='black', lw=0.8)
ax.set_xlabel('Time (s)'); ax.set_ylabel('Force (N) / Vel'); ax.set_title('Tangential Friction Opposing Velocity'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

fig.tight_layout()
curve_path = OUT / f'{tag}_curves.png'
fig.savefig(curve_path, dpi=150)
print(f'SAVED {curve_path}', flush=True)

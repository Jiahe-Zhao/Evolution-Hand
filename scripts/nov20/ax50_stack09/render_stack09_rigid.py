"""Render AX50 RigidTactile Scene 09 dual-view video (Left: AX50 overhead tripod; Right: stack close-up) and curves."""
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

OUT = ROOT / 'outputs/nov20/ax50_stack09'
tag = sys.argv[1] if len(sys.argv) > 1 else 'elliptic_v1'

z = np.load(OUT / f'{tag}_traj.npz', allow_pickle=True)
poses = z['body_q']
names = [str(x) for x in z['body_names']]
rows = list(csv.DictReader((OUT / f'{tag}.csv').open()))
i_upper = poses.shape[1] - 2
i_lower = poses.shape[1] - 1
skin = VisualSkin('left', names, device='cpu')

m = mj.MjModel.from_xml_path(str(OUT / 'stack_clean.xml'))
d = mj.MjData(m)
mj.mj_forward(m, d)

world_meshes = []
upper_meshes = []
lower_meshes = []
i_u_mj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'upper')
i_l_mj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'lower')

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
    elif gtype == mj.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[gi]
        v0 = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
        f0 = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]].copy()
    else:
        continue
    lp = m.geom_pos[gi]
    lq = m.geom_quat[gi]
    rm = R.from_quat([lq[1], lq[2], lq[3], lq[0]]).as_matrix()
    if b_id == i_u_mj:
        upper_meshes.append((v0 @ rm.T + lp, f0, rgb, gname))
    elif b_id == i_l_mj:
        lower_meshes.append((v0 @ rm.T + lp, f0, rgb, gname))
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

cam_full = camera([-0.095, 0.018, 0.040], [-0.45, -0.80, 0.48], 2600)
cam_stack = camera([-0.100, 0.025, 0.024], [0.25, -0.85, 0.45], 5000)

frames = []
for i in range(0, len(rows), 2):
    r = rows[i]
    bq = poses[i]
    up = bq[i_upper]; ur = R.from_quat(up[3:]).as_matrix()
    lo = bq[i_lower]; lr = R.from_quat(lo[3:]).as_matrix()
    cur_u = [(v0 @ ur.T + up[:3], f0, rgb, nm) for (v0, f0, rgb, nm) in upper_meshes]
    cur_l = [(v0 @ lr.T + lo[:3], f0, rgb, nm) for (v0, f0, rgb, nm) in lower_meshes]
    v_skin, f_skin = skin.update(bq[:len(names)])
    full_m = [(v_skin, f_skin, [222, 174, 143], 'AX50 skin')] + world_meshes + cur_l + cur_u
    stack_m = world_meshes + cur_l + cur_u

    left = np.asarray(panel(full_m, cam_full))
    right = np.asarray(panel(stack_m, cam_stack))
    im = Image.fromarray(np.hstack([left, right]))
    dr = ImageDraw.Draw(im)
    t_s = float(r['time_s'])
    dr.rectangle([0, 0, 1200, 28], fill=(22, 30, 34))
    dr.text((10, 7), f'AX50 RigidTactile | 09 {tag} | t={t_s:.2f}s | {r["phase"]:8s} | lift={float(r["lift_mm"]):+.1f}mm', fill='white')
    dr.text((610, 7), f'Stack Close-Up | dz={float(r["rel_dz_mm"]):.2f}mm | xy={float(r["rel_xy_mm"]):.2f}mm | tilt={float(r["tilt_deg"]):.2f}deg | q={r["qualified"]}', fill='white')
    frames.append(np.asarray(im))

h_img, w_img = frames[0].shape[:2]
video_path = OUT / f'{tag}.mp4'
subprocess.run(
    ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w_img}x{h_img}', '-r', '30', '-i', '-', '-pix_fmt', 'yuv420p', str(video_path)],
    input=np.asarray(frames, dtype=np.uint8).tobytes(),
    check=True,
)
print(f'RENDERED {video_path} frames={len(frames)}', flush=True)

# 4-panel verification curves
ts = np.array([float(r['time_s']) for r in rows])
lift = np.array([float(r['lift_mm']) for r in rows])
dz = np.array([float(r['rel_dz_mm']) for r in rows])
xy = np.array([float(r['rel_xy_mm']) for r in rows])
tilt = np.array([float(r['tilt_deg']) for r in rows])
lo_d = np.array([float(r['lower_disp_mm']) for r in rows])
f_th = np.array([float(r['f_th']) for r in rows])
f_ix = np.array([float(r['f_ix']) for r in rows])
f_md = np.array([float(r['f_other']) for r in rows])
f_ul = np.array([float(r['f_ul']) for r in rows])
qual = np.array([int(r['qualified']) for r in rows])

fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), sharex=True)
fig.suptitle(f'Scene 09 Irregular Stone Stacking (AX50 RigidTactile | {tag})', fontsize=13, fontweight='bold')

ax = axes[0, 0]
ax.plot(ts, lift, lw=2, color='#1f77b4', label='Upper Lift (mm)')
ax.axhline(10.0, ls='--', color='#d62728', lw=1.1, label='10 mm Lift Threshold')
ax.set_ylabel('Lift (mm)'); ax.set_title('Upper Stone Vertical Trajectory'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(ts, dz, lw=2, color='#2ca02c', label='Rel Height dz (mm)')
ax.plot(ts, xy, lw=1.6, color='#9467bd', label='Rel XY Offset (mm)')
ax.axhspan(12.5, 15.5, color='#2ca02c', alpha=0.12, label='14 +/- 1.5 mm Band')
ax.set_ylabel('mm'); ax.set_title('Relative Center Height & XY Offset'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(ts, tilt, lw=1.8, color='#ff7f0e', label='Upper Tilt (deg)')
ax.plot(ts, lo_d, lw=1.8, color='#8c564b', label='Lower 3D Disp (mm)')
ax.axhline(10.0, ls='--', color='#d62728', lw=1.0, label='10 deg / 10 mm Limit')
ax.fill_between(ts, 0, qual * 20, color='#2ca02c', alpha=0.15, label='Qualified Hand-Free')
ax.set_xlabel('Time (s)'); ax.set_ylabel('deg / mm'); ax.set_title('Tilt, Base Stability & Qualified Window'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot(ts, f_th, lw=1.6, color='#1f77b4', label='Thumb N')
ax.plot(ts, f_ix, lw=1.6, color='#2ca02c', label='Index N')
ax.plot(ts, f_md, lw=1.4, color='#ff7f0e', label='Middle N')
ax.plot(ts, f_ul * 10, lw=1.6, color='#d62728', ls='--', label='Upper-Lower Contact (x10 N)')
ax.set_xlabel('Time (s)'); ax.set_ylabel('Force (N)'); ax.set_title('Tripod Grip & Stone-Stone Contact'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

fig.tight_layout()
curve_path = OUT / f'{tag}_curves.png'
fig.savefig(curve_path, dpi=150)
print(f'SAVED {curve_path}', flush=True)

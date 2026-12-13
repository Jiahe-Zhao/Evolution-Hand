"""Render AX50 RigidTactile Scene 19 dual-view video and 4-panel verification curves."""
from pathlib import Path
import json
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

RIGID_REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
if str(RIGID_REPO) not in sys.path:
    sys.path.insert(0, str(RIGID_REPO))

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
sys.path.insert(0, str(ROOT / 'scripts/nov20/ax50_card19'))
from card_runtime import create_card_hand, OUT_DIR, CX, CY, TABLE_Z, CARD_COUNT, CARD_CORNERS  # noqa: E402
import newton  # noqa: E402
import warp as wp  # noqa: E402

pkg = ROOT / 'outputs/ax50_visualskin_v3_0_0'
sys.path[:0] = [str(pkg), str(pkg / 'tools')]
import ax50_visualskin  # noqa: F401
from ax50_visualskin.visual import VisualSkin  # noqa: E402
from smooth_render import panel  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else 'slide_cpu_v25'
z = np.load(OUT_DIR / f'{tag}_traj.npz', allow_pickle=True)
metrics = json.loads((OUT_DIR / f'{tag}_metrics.json').read_text())

times = z['times']
poses = z['poses']          # (T, 5, 7)
init_poses = z['init_poses']
top_f = z['top_f']
top_c = z['top_c']
other_c = z['other_c']
layer_loads = z['layer_loads']
q_traj = z['q_traj']        # (T//4, nq)
mount_pos = z['mount_pos']
mount_quat = z['mount_quat']

# Reconstruct body_q for every frame in q_traj via fast CPU FK
h = create_card_hand(position=mount_pos.tolist(), orientation=mount_quat.tolist(), device='cpu', tag=f'{tag}_ren')
bnames = list(h.body_names)
skin = VisualSkin('left', bnames, device='cpu')
body_q_frames = []
qd0 = np.zeros_like(h.state.joint_qd.numpy())
wp.copy(h.state.joint_qd, wp.array(qd0, dtype=wp.float32, device=h.model.device))
for q in q_traj:
    wp.copy(h.state.joint_q, wp.array(q, dtype=wp.float32, device=h.model.device))
    newton.eval_fk(h.model, h.state.joint_q, h.state.joint_qd, h.state)
    body_q_frames.append(h.state.body_q.numpy().copy())
body_q_frames = np.asarray(body_q_frames)

# Load object meshes from clean card XML
xml_path = OUT_DIR / f'card19_{tag}.xml'
m = mj.MjModel.from_xml_path(str(xml_path))
d = mj.MjData(m)
mj.mj_forward(m, d)

world_meshes = []
card_meshes = [[] for _ in range(CARD_COUNT)]
card_mj_ids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f'card{i + 1}') for i in range(CARD_COUNT)]

for gi in range(m.ngeom):
    gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f'g{gi}'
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
    if b_id in card_mj_ids:
        ci = card_mj_ids.index(b_id)
        card_meshes[ci].append((v0 @ rm.T + lp, f0, rgb, gname))
    else:
        pos = d.geom_xpos[gi]
        rot = d.geom_xmat[gi].reshape(3, 3)
        world_meshes.append((v0 @ rot.T + pos, f0, rgb, gname))


def camera(aim, view, scale, w=600, h=448):
    zz = np.asarray(view, dtype=float)
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    b = np.array([xx, -np.cross(zz, xx), zz]).T
    return b, scale, np.array([w / 2.0, h / 2.0, 0.0]) - np.asarray(aim) @ b * scale


def scene_items(bq, card_p, with_hand=True):
    items = []
    if with_hand:
        v_skin, f_skin = skin.update(bq[:len(bnames)])
        items.append((v_skin, f_skin, [222, 174, 143], 'AX50 skin'))
    for item in world_meshes:
        items.append(item)
    for ci in range(CARD_COUNT):
        cp = card_p[ci, :3]
        cr = R.from_quat(card_p[ci, 3:]).as_matrix()
        for v, f, rgb, nm in card_meshes[ci]:
            items.append((v @ cr.T + cp, f, rgb, nm))
    return items


delta_x_mm = (poses[:, :, 0] - init_poses[None, :, 0]) * 1000.0
com_d_mm = np.linalg.norm(poses[:, :, :3] - init_poses[None, :, :3], axis=-1) * 1000.0

step_stride = 2
W, H = 600, 448
mp4_path = OUT_DIR / f'{tag}.mp4'
proc = subprocess.Popen(
    ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
     '-s', f'{2 * W}x{H}', '-r', '30', '-i', '-',
     '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', str(mp4_path)],
    stdin=subprocess.PIPE,
)

cam_left = camera([CX + 0.010, CY + 0.015, TABLE_Z + 0.025], [-0.45, -0.80, 0.48], 2200, W, H)
cam_right = camera([CX + 0.015, CY, TABLE_Z + 0.004], [0.10, -0.88, 0.45], 4400, W, H)

mid_frame_saved = False
n_frames = len(body_q_frames)
for fi in range(0, n_frames, step_stride):
    raw_i = min(fi * 4, len(times) - 1)
    t_now = float(times[raw_i])
    bq = body_q_frames[fi]
    cp = poses[raw_i]

    img_l = np.asarray(panel(scene_items(bq, cp, with_hand=True), cam_left))
    img_r = np.asarray(panel(scene_items(bq, cp, with_hand=False), cam_right))
    im = Image.fromarray(np.hstack([img_l, img_r]))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 2 * W, 26], fill=(22, 28, 34))
    dr.text((10, 6), f'AX50 RigidTactile | Scene 19 Card Sorting | t={t_now:.2f}s | Fn={top_f[raw_i]:.3f}N', fill=(245, 245, 245))
    dx_str = ' / '.join(f'{delta_x_mm[raw_i, i]:+.1f}' for i in range(CARD_COUNT))
    dr.text((W + 10, 6), f'Cards 1..5 dX (mm): {dx_str}', fill=(245, 245, 245))
    proc.stdin.write(np.asarray(im).tobytes())

    if not mid_frame_saved and t_now >= 1.85:
        im.save(OUT_DIR / f'{tag}_frame.png')
        mid_frame_saved = True

proc.stdin.close()
assert proc.wait() == 0, 'ffmpeg failed'
print(f'Saved video: {mp4_path}', flush=True)

# Generate 4-panel verification curves
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=140)
fig.suptitle(f'AX50 RigidTactile Scene 19 ({tag}) — Rel={metrics["relative_mm"]:.2f} mm, MaxLowerCorner={max(metrics["max_corner_mm"][:4]):.2f} mm, PASS={metrics["success"]}', fontsize=11, fontweight='bold')

card_cols = ['#546699', '#b5704c', '#6b967a', '#d1b075', '#52a6ad']
# Panel 1: X displacement of all 5 cards
ax = axes[0, 0]
for i in range(CARD_COUNT):
    lw = 2.2 if i == 4 else 1.2
    ax.plot(times, delta_x_mm[:, i], color=card_cols[i], lw=lw, label=f'card{i + 1}' + (' (top)' if i == 4 else ''))
ax.axhline(30.0, color='green', ls='--', lw=1.0, label='top gate (30 mm)')
ax.axhline(5.0, color='red', ls=':', lw=1.0, label='lower limit (5 mm)')
ax.set_ylabel('Signed X displacement (mm)')
ax.set_title('Card X Displacement (Bottom 1 -> Top 5)')
ax.legend(fontsize=7.5, loc='upper left', ncol=2)
ax.grid(alpha=0.3)

# Panel 2: Lower 4 cards 3D corner displacement over time
ax = axes[0, 1]
for i in range(4):
    rot_t = R.from_quat(poses[:, i, 3:]).as_matrix()
    pts_t = np.einsum('tij,vj->tvi', rot_t, CARD_CORNERS) + poses[:, i, None, :3]
    pts_0 = R.from_quat(init_poses[i, 3:]).apply(CARD_CORNERS) + init_poses[i, :3]
    cmax = 1000.0 * np.linalg.norm(pts_t - pts_0[None, :, :], axis=2).max(axis=1)
    ax.plot(times, cmax, color=card_cols[i], lw=1.5, label=f'card{i + 1} (max {cmax.max():.2f} mm)')
ax.axhline(5.0, color='red', ls='--', lw=1.0, label='gate <= 5.0 mm')
ax.set_ylabel('Max 3D corner disp (mm)')
ax.set_title('Lower 4 Cards Max Outer-Corner 3D Drift')
ax.legend(fontsize=8, loc='upper left')
ax.grid(alpha=0.3)

# Panel 3: Hand-card5 normal force & hand-free tail
ax = axes[1, 0]
ax.plot(times, top_f, color='#2c7bb6', lw=1.3, label='Hand->card5 Fn (N)')
ax.axvspan(times[-1] - 0.25, times[-1], color='#d9f0d3', alpha=0.6, label='Final 0.25s hand-free gate')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Normal force (N)')
ax.set_title(f'Hand-Card5 Force (median slide={metrics["median_slide_force_N"]:.3f} N, free={metrics["final_hand_free"]})')
ax.legend(fontsize=8, loc='upper right')
ax.grid(alpha=0.3)

# Panel 4: Inter-layer normal loads (card1-2 .. card4-5)
ax = axes[1, 1]
for i in range(4):
    ax.plot(times, layer_loads[:, i], lw=1.2, label=f'card{i + 1}-card{i + 2}')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Inter-card normal load (N)')
ax.set_title('Inter-Layer Normal Loads')
ax.legend(fontsize=8, loc='upper right')
ax.grid(alpha=0.3)

plt.tight_layout()
curves_path = OUT_DIR / f'{tag}_curves.png'
fig.savefig(curves_path)
plt.close(fig)
print(f'Saved curves: {curves_path}', flush=True)

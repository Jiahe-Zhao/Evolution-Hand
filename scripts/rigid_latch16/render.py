"""Render AX50 latch-16 dual-view video (left: full scene with AX50 skin, right: mechanism only) and curves."""

# Resolve this checkout, not the original experiment machine.
from pathlib import Path as _EvoPath
import sys as _evo_sys
_EVOLUTION_ROOT = next(p for p in _EvoPath(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
_evo_sys.path.insert(0, str(_EVOLUTION_ROOT))
from portable_runtime import bootstrap as _evo_bootstrap
_evo_bootstrap()
from pathlib import Path
import csv
import json
import sys
import numpy as np
import mujoco as mj
import trimesh

ROOT = Path((str(_EVOLUTION_ROOT)))
pkg = ROOT / 'outputs/ax50_visualskin_v3_0_0'
sys.path[:0] = [str(pkg), str(pkg / 'tools')]
import ax50_visualskin  # noqa: F401
from ax50_visualskin.visual import VisualSkin
from smooth_render import panel
import subprocess

OUT = ROOT / 'outputs/rigid_latch16'
mode = sys.argv[1]
side=mode.split('_')[0]
contacts=json.loads((OUT/(mode+'_contacts.json')).read_text())
rows=list(csv.DictReader((OUT/(mode+'.csv')).open()))
meta=json.loads((OUT/(mode+'_result.json')).read_text())
z = np.load(OUT / f'{mode}.npz')
poses = z['body_q']
times = z['time']
bolt_mm = np.array([float(r['bolt_mm']) for r in rows])
lid_deg = np.array([float(r['lid_deg']) for r in rows])
skin = VisualSkin(side, list(z['body_names']), device='cpu')
m = mj.MjModel.from_xml_path(str(ROOT/meta['object_xml']))
d = mj.MjData(m)
# Joint qpos addresses in clean XML
q_bolt_adr = m.jnt_qposadr[m.joint('slide_bolt').id]
q_lid_adr = m.jnt_qposadr[m.joint('lid_hinge').id]

parts = []
for g in range(m.ngeom):
    name = m.geom(g).name
    if name == 'floor':
        continue
    typ = m.geom_type[g]
    sz = m.geom_size[g]
    if typ == mj.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=sz * 2)
        v, f = np.array(mesh.vertices), np.array(mesh.faces)
    elif typ == mj.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=sz[0], height=sz[1] * 2, count=[8, 12])
        v = np.array(mesh.vertices)
        v -= v.mean(0)
        f = np.array(mesh.faces)
    else:
        continue
    parts.append((g, v, f, np.array(m.geom_rgba[g, :3]) * 255.0, name))

def camera(aim, view, scale, w=600, h=448):
    zz = np.asarray(view, dtype=float)
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    b = np.array([xx, -np.cross(zz, xx), zz]).T
    return b, scale, np.array([w / 2.0, h / 2.0, 0.0]) - np.asarray(aim) @ b * scale

def fit_camera(points,view):
    basis=camera([0,0,0],view,1)[0];projected=np.asarray(points)@basis
    lo,hi=projected.min(0),projected.max(0);center=(lo+hi)/2
    scale=min(510/max(hi[0]-lo[0],1e-6),350/max(hi[1]-lo[1],1e-6))
    return basis,scale,np.array([300,242,0])-center*scale
all_points=[];object_points=[]
for at in np.linspace(0,len(times)-1,16,dtype=int):
    d.qpos[q_bolt_adr]=bolt_mm[at]/1000;d.qpos[q_lid_adr]=np.deg2rad(lid_deg[at]);mj.mj_kinematics(m,d)
    pts=np.concatenate([v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for g,v,f,col,name in parts])
    object_points.extend(pts);all_points.extend(pts);all_points.extend(skin.update(poses[at])[0])
cam_left=fit_camera(all_points,[.55,-.75,.45]);cam_right=fit_camera(object_points,[.65,.65,.45])

def render_frame(i):
    d.qpos[q_bolt_adr] = bolt_mm[i] / 1000.0
    d.qpos[q_lid_adr] = np.deg2rad(lid_deg[i])
    mj.mj_kinematics(m, d)
    obj_meshes = []
    for g, v, f, col, name in parts:
        obj_meshes.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g], f, col, name))
    v_skin, f_skin = skin.update(poses[i])
    hand_meshes = [
        (v_skin, f_skin, [222, 174, 143], 'AX50 display skin'),
    ]
    left = panel(hand_meshes + obj_meshes, cam_left)
    right = panel(obj_meshes, cam_right)
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.hstack([left, right]))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 1200, 26], fill=(22, 30, 34))
    dr.text((10, 6), f'{mode} | Rigid AX50 | 1x | t={times[i]:.2f}s | '+('PASS' if meta['passed'] else meta['stop']), fill='white')
    dr.text((610, 6), f'Mechanism view | bolt={bolt_mm[i]:.1f}mm | lid={lid_deg[i]:.1f}deg', fill='white')
    for event in contacts[i]:
        if event['hand']=='mechanism':continue
        xy=np.array(event['point'])@cam_left[0]*cam_left[1]+cam_left[2]
        dr.ellipse((xy[0]-3,xy[1]-3,xy[0]+3,xy[1]+3),fill=(255,50,20))
        end=(np.array(event['point'])+.006*np.array(event['force_on_hand']))@cam_left[0]*cam_left[1]+cam_left[2]
        dr.line((xy[0],xy[1],end[0],end[1]),fill=(255,50,20),width=2)
    return np.asarray(im)

# Render at 25 fps (stride=4 from 100Hz, or stride=2 for 50fps -> 2x slow-mo at 25fps)
stride = 4
ids=np.unique(np.r_[np.arange(0,len(times),stride),len(times)-1]);frames = [render_frame(i) for i in ids if np.isfinite(poses[i]).all()]
from PIL import Image
Image.fromarray(frames[-1]).save(OUT/(mode+'_final.png'))
Image.fromarray(frames[len(frames)//2]).save(OUT/(mode+'_preview.png'))
h_img, w_img = frames[0].shape[:2]
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w_img}x{h_img}', '-r', '25', '-i', '-', '-pix_fmt', 'yuv420p', str(OUT / f'{mode}_1x.mp4')], input=np.asarray(frames, dtype=np.uint8).tobytes(), check=True)
print(f'RENDERED {mode}.mp4 frames={len(frames)}', flush=True)

# Plot curves
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
trace=rows
fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
axes[0].plot(times, bolt_mm, label='slide_bolt (mm)')
axes[0].axhline(8.0, color='r', linestyle='--', label='unlock 8 mm')
axes[0].set_ylabel('Bolt (mm)')
axes[0].legend()
axes[1].plot(times, lid_deg, label='lid_hinge (deg)')
axes[1].axhline(60.0, color='g', linestyle='--', label='open 60 deg')
axes[1].axhline(3.0, color='r', linestyle=':', label='locked tol 3 deg')
axes[1].set_ylabel('Lid (deg)')
axes[1].legend()
axes[2].plot(times, [float(r['index_bolt_N']) for r in trace], label='index-bolt N')
axes[2].plot(times, [float(r['index_lid_N']) for r in trace], label='index-lid N')
axes[2].plot(times, [float(r['ear_tongue_N']) for r in trace], label='ear-tongue N')
axes[2].set_ylabel('Normal force (N)')
axes[2].set_xlabel('Time (s)')
axes[2].legend()
plt.tight_layout()
plt.savefig(OUT / f'{mode}_curves.png', dpi=150)
print(f'SAVED {mode}_curves.png', flush=True)

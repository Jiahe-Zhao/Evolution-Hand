"""Run AX50 rigid-tactile Scene 10 bone bead threading using antipodal rigid-pad grasp."""
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import warp as wp
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from bead_runtime import create_bead_hand, measure, ROOT, OUT_DIR, INIT_POS, INIT_YAW, ROD_XY, ZT, ZB, H, RAD
import newton

t0_wall = time.perf_counter()
tag = os.environ.get('TAG', 'bead_anti_v1')
indent_mm = float(os.environ.get('INDENT_MM', '1.8'))
open_mm = float(os.environ.get('OPEN_MM', '4.5'))
roll_deg = float(os.environ.get('ROLL_DEG', '0.0'))
z_app = float(os.environ.get('Z_APP', '0.035'))
lift_z = float(os.environ.get('LIFT_Z', '0.022'))
thread_z = float(os.environ.get('THREAD_Z', '0.0315'))
dx_grasp = float(os.environ.get('DX_GRASP', '0.000'))
dy_grasp = float(os.environ.get('DY_GRASP', '0.000'))
dz_grasp = float(os.environ.get('DZ_GRASP', '0.000'))
rod_dx = float(os.environ.get('ROD_DX', '0.000'))
rod_dy = float(os.environ.get('ROD_DY', '0.000'))
cap_th = float(os.environ.get('CAP_TH', '0.20'))
cap_ix = float(os.environ.get('CAP_IX', '0.10'))
mu_val = float(os.environ.get('MU', '0.90'))
BEAD_HALF_W = 0.0072  # 14.4 mm narrow width / 2

RIGID_ASSETS = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file()) / 'assets/rigid_pebble_1130'
cand = json.loads((RIGID_ASSETS / 'candidate.json').read_text())
anti = json.loads((RIGID_ASSETS / 'antipodal_com0_left.json').read_text())
q_anti = np.array(anti['q'], dtype=float)  # 27 dims: 6 wrist + 21 hand
lp_th = np.array(anti['pad_local'][0], dtype=float)
lp_ix = np.array(anti['pad_local'][1], dtype=float)
ln_th = np.array(anti['pad_normal_local'][0], dtype=float)
ln_ix = np.array(anti['pad_normal_local'][1], dtype=float)
ln_th /= np.linalg.norm(ln_th)
ln_ix /= np.linalg.norm(ln_ix)

# Compute exact world mount pose so antipodal pads straddle bead narrow axis at INIT_POS
def compute_mount():
    base_pos = np.array(cand['position'], dtype=float) + np.array([0.0, 0.0, 0.05])
    base_quat = np.array(cand['orientation'], dtype=float)
    tmp = create_bead_hand(position=base_pos.tolist(), orientation=base_quat.tolist(), device='cuda:0')
    q = tmp.state.joint_q.numpy().copy()
    q[tmp.action_indices] = q_anti * tmp.signs
    # Tuck unused fingers 3,4,5 out of the way
    for k in (10, 14, 18):
        q[tmp.action_indices[k]] = -0.16 * tmp.signs[k]
        for j, val in zip((1, 2, 3), (0.45, 0.55, 0.45)):
            q[tmp.action_indices[k + j]] = val * tmp.signs[k + j]
    qd = np.zeros_like(tmp.state.joint_qd.numpy())
    wp.copy(tmp.state.joint_q, wp.array(q, dtype=wp.float32, device=tmp.model.device))
    wp.copy(tmp.state.joint_qd, wp.array(qd, dtype=wp.float32, device=tmp.model.device))
    newton.eval_fk(tmp.model, tmp.state.joint_q, tmp.state.joint_qd, tmp.state)
    bq = tmp.state.body_q.numpy()
    i_th = tmp.body_names.index('link_1_2')
    i_ix = tmp.body_names.index('link_2_3')
    i_palm = next(i for i, n in enumerate(tmp.body_names) if 'palm' in n or 'base' in n or 'hand' in n or 'link_0' in n); print('body_names[:8]=', tmp.body_names[:8], 'i_palm=', i_palm, tmp.body_names[i_palm], flush=True)
    p_th0 = bq[i_th, :3] + R.from_quat(bq[i_th, 3:]).apply(lp_th)
    p_ix0 = bq[i_ix, :3] + R.from_quat(bq[i_ix, 3:]).apply(lp_ix)
    n_th0 = R.from_quat(bq[i_th, 3:]).apply(ln_th)
    n_ix0 = R.from_quat(bq[i_ix, 3:]).apply(ln_ix)
    mid0 = 0.5 * (p_th0 + p_ix0)
    v0 = p_th0 - p_ix0
    gap0 = float(np.linalg.norm(v0))
    v0 /= gap0
    # Align v0 to bead narrow axis [-sin(INIT_YAW), cos(INIT_YAW), 0]
    target_v = np.array([np.sin(INIT_YAW), -np.cos(INIT_YAW), 0.0])
    axis = np.cross(v0, target_v)
    axis /= max(1e-12, np.linalg.norm(axis))
    angle = np.arccos(np.clip(np.dot(v0, target_v), -1.0, 1.0))
    rt = R.from_rotvec(np.deg2rad(roll_deg) * target_v) * R.from_rotvec(angle * axis)
    # Bake wrist offset q_anti[:6] directly into the static palm mount!
    palm_pos0 = bq[i_palm, :3]
    palm_rot0 = R.from_quat(bq[i_palm, 3:])
    pinch_center = INIT_POS + np.array([dx_grasp, dy_grasp, dz_grasp])
    target_mount = pinch_center + rt.apply(palm_pos0 - mid0)
    rot_mount = rt * palm_rot0
    print(f'antipodal init: gap0={gap0*1000:.2f}mm dot(n_th,n_ix)={np.dot(n_th0,n_ix0):.4f}', flush=True)
    return target_mount, rot_mount, pinch_center, target_v

target_mount, rot_mount, pinch_center0, target_v = compute_mount()
MOUNT_POS = target_mount + np.array([0.0, 0.0, z_app])
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()
MOUNT_OFF = target_mount - pinch_center0

h = create_bead_hand(position=MOUNT_POS.tolist(), orientation=QUAT, device='cuda:0', mu=mu_val)
n_dof = len(h.action_names)

# Apply finger torque caps (same policy as rigid_pebble run_antipodal.py)
caps = h.caps.numpy()
finger_idx_th = [22, 23, 24, 25, 26]
finger_idx_ix = [6, 7, 8, 9]
for k in finger_idx_th:
    caps[h.action_indices[k]] = cap_th
for k in finger_idx_ix:
    caps[h.action_indices[k]] = cap_ix
h.caps.assign(caps)

# Build fast MuJoCo FK helper to solve exact antipodal finger poses at any half-gap
mj_m = h.rigid.mj_model
mj_d = mujoco.MjData(mj_m)
j_map = []
for j, label in enumerate(h.model.joint_label):
    short = str(label).rsplit('/', 1)[-1]
    cands = [i for i in range(mj_m.njnt) if mj_m.joint(i).name.endswith('_Joints_' + short) or mj_m.joint(i).name.endswith('_' + short)]
    if not cands:
        continue
    mid = cands[0]
    n = 7 if mj_m.jnt_type[mid] == mujoco.mjtJoint.mjJNT_FREE else 1
    start = int(h.model.joint_q_start.numpy()[j])
    j_map.append((start, int(mj_m.jnt_qposadr[mid]), n))

mj_th_id = [i for i in range(mj_m.nbody) if mj_m.body(i).name.endswith('link_1_2')][0]
mj_ix_id = [i for i in range(mj_m.nbody) if mj_m.body(i).name.endswith('link_2_3')][0]
q_template = h.state.joint_q.numpy().copy()

def pad_fk(canonical_action):
    q = q_template.copy()
    q[h.action_indices] = canonical_action * h.signs
    for start, adr, n in j_map:
        v = q[start:start + n]
        if n == 7:
            mj_d.qpos[adr:adr + 7] = v[[0, 1, 2, 6, 3, 4, 5]]
        else:
            mj_d.qpos[adr] = v[0]
    mujoco.mj_forward(mj_m, mj_d)
    r_th = mj_d.xmat[mj_th_id].reshape(3, 3)
    r_ix = mj_d.xmat[mj_ix_id].reshape(3, 3)
    p_th = mj_d.xpos[mj_th_id] + r_th @ lp_th
    p_ix = mj_d.xpos[mj_ix_id] + r_ix @ lp_ix
    n_th = r_th @ ln_th
    n_ix = r_ix @ ln_ix
    return p_th, p_ix, n_th, n_ix

base_action = np.zeros(n_dof, dtype=float)
base_action[6:27] = q_anti[6:27].copy()
for k in (10, 14, 18):
    base_action[k] = -0.16
    base_action[k + 1:k + 4] = [0.45, 0.55, 0.45]

# Wrist offset to move from MOUNT_POS down to target_mount (pinch_center0)
wrist_at_grasp = R_MOUNT.T @ (target_mount - MOUNT_POS)
base_at_grasp = base_action.copy()
base_at_grasp[:3] = wrist_at_grasp

# Verify FK at grasp
p_th_b, p_ix_b, n_th_b, n_ix_b = pad_fk(base_at_grasp)
print(f'at_grasp FK: mid={(0.5*(p_th_b+p_ix_b)).round(5).tolist()} bead={pinch_center0.round(5).tolist()} gap={(np.linalg.norm(p_th_b-p_ix_b))*1000:.2f}mm', flush=True)

active_idx = np.array(finger_idx_ix + finger_idx_th, dtype=int)
lo_f = h.action_lower[active_idx]
hi_f = h.action_upper[active_idx]

def solve_antipodal_pose(half_gap_m, seed_action, n_w=0.35):
    des_th = pinch_center0 + half_gap_m * target_v
    des_ix = pinch_center0 - half_gap_m * target_v
    des_nth = -target_v
    des_nix = target_v
    x0 = np.clip(seed_action[active_idx], lo_f + 1e-6, hi_f - 1e-6)
    def res_fn(x):
        a = seed_action.copy()
        a[active_idx] = x
        pth, pix, nth, nix = pad_fk(a)
        return np.r_[
            100.0 * (pth - des_th),
            100.0 * (pix - des_ix),
            n_w * (nth - des_nth),
            n_w * (nix - des_nix),
            0.02 * (x - x0),
        ]
    sol = least_squares(res_fn, x0, bounds=(lo_f, hi_f), max_nfev=120)
    out = seed_action.copy()
    out[active_idx] = sol.x
    pth, pix, nth, nix = pad_fk(out)
    err_mm = max(np.linalg.norm(pth - des_th), np.linalg.norm(pix - des_ix)) * 1000.0
    print(f'  solved half_gap={half_gap_m*1000:.2f}mm -> err={err_mm:.2f}mm dot_n=({np.dot(nth,des_nth):.3f},{np.dot(nix,des_nix):.3f})', flush=True)
    return out

pose_touch_full = solve_antipodal_pose(BEAD_HALF_W, base_at_grasp)
pose_open_full = solve_antipodal_pose(BEAD_HALF_W + open_mm * 1e-3, pose_touch_full, n_w=0.35)
pose_pinch_full = solve_antipodal_pose(BEAD_HALF_W - indent_mm * 1e-3, pose_touch_full)

pose_open = pose_open_full.copy(); pose_open[:6] = 0.0
pose_touch = pose_touch_full.copy(); pose_touch[:6] = 0.0
pose_pinch = pose_pinch_full.copy(); pose_pinch[:6] = 0.0

smooth = lambda u: float(np.clip(u, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(u, 0.0, 1.0)))

sb = h.model.shape_body.numpy()
slabels = [str(x).rsplit('/', 1)[-1] for x in h.model.shape_label]
i_th = h.body_names.index('link_1_2')
i_ix = h.body_names.index('link_2_3')
ROD_TARGET = ROD_XY + np.array([rod_dx, rod_dy])

total_time = 2.80
n_steps = int(round(total_time / 0.01))
rows = []
body_traj = []
bead_poses = []

for step_i in range(n_steps):
    t = step_i * 0.01
    p_des = pinch_center0.copy()
    app_shift = 0.0 * target_v
    if t < 0.30:
        u = smooth(t / 0.30)
        target = pose_open * u
        p_des = pinch_center0 + app_shift
        p_des[2] = pinch_center0[2] + z_app
        phase = 'preshape'
    elif t < 0.70:
        u = smooth((t - 0.30) / 0.40)
        target = pose_open.copy()
        p_des = pinch_center0 + app_shift
        p_des[2] = pinch_center0[2] + z_app * (1.0 - u)
        phase = 'approach'
    elif t < 1.05:
        u = smooth((t - 0.70) / 0.35)
        target = (1.0 - u) * pose_open + u * pose_pinch
        p_des = pinch_center0 + (1.0 - u) * app_shift
        phase = 'pinch'
    elif t < 1.25:
        target = pose_pinch.copy()
        phase = 'clamp'
    elif t < 1.60:
        u = smooth((t - 1.25) / 0.35)
        target = pose_pinch.copy()
        p_des[2] = pinch_center0[2] + lift_z * u
        phase = 'lift'
    elif t < 2.10:
        u = smooth((t - 1.60) / 0.50)
        target = pose_pinch.copy()
        p_des[0] = (1.0 - u) * pinch_center0[0] + u * ROD_TARGET[0]
        p_des[1] = (1.0 - u) * pinch_center0[1] + u * ROD_TARGET[1]
        p_des[2] = pinch_center0[2] + lift_z
        phase = 'move_rod'
    elif t < 2.55:
        u = smooth((t - 2.10) / 0.45)
        target = pose_pinch.copy()
        p_des[0] = ROD_TARGET[0]
        p_des[1] = ROD_TARGET[1]
        p_des[2] = (1.0 - u) * (pinch_center0[2] + lift_z) + u * thread_z
        phase = 'thread'
    else:
        target = pose_pinch.copy()
        p_des[0] = ROD_TARGET[0]
        p_des[1] = ROD_TARGET[1]
        p_des[2] = thread_z
        phase = 'hold'

    target[:3] = R_MOUNT.T @ (p_des + MOUNT_OFF - MOUNT_POS)
    target[3:6] = 0.0
    target = np.clip(target, h.action_lower, h.action_upper)
    h.set_targets(target)
    h.advance(0.01)

    bq = h.state.body_q.numpy()
    bp = bq[h.bead_body].copy()
    bead_poses.append(bp)
    depth_mm, gap_mm, tilt_deg = measure(bp)

    rec = h.contact_records()
    f_th = f_ix = f_other = f_rod = f_pad = 0.0
    for j in range(len(rec['shape0'])):
        b0, b1 = int(sb[rec['shape0'][j]]), int(sb[rec['shape1'][j]])
        if h.bead_body not in (b0, b1):
            continue
        other_s = rec['shape1'][j] if b0 == h.bead_body else rec['shape0'][j]
        other_b = b1 if b0 == h.bead_body else b0
        fn = float(np.linalg.norm(rec['force_on_shape0_world_N'][j]))
        if other_b == i_th:
            f_th += fn
        elif other_b == i_ix:
            f_ix += fn
        elif 0 <= other_b < h.hand_body_count:
            f_other += fn
        else:
            lbl = slabels[other_s]
            if 'rod' in lbl:
                f_rod += fn
            else:
                f_pad += fn

    held = (f_th > 0.01) and (f_ix > 0.01)
    row = dict(
        time_s=round(t + 0.01, 3), phase=phase,
        x_mm=round(bp[0] * 1000, 3), y_mm=round(bp[1] * 1000, 3), z_mm=round(bp[2] * 1000, 3),
        lift_mm=round((bp[2] - INIT_POS[2]) * 1000, 3),
        depth_mm=round(depth_mm, 3), gap_mm=round(gap_mm, 3),
        tilt_deg=round(tilt_deg, 3),
        rod_dx_mm=round((bp[0] - ROD_XY[0]) * 1000, 3),
        rod_dy_mm=round((bp[1] - ROD_XY[1]) * 1000, 3),
        thumb_N=round(f_th, 4), index_N=round(f_ix, 4),
        other_N=round(f_other, 4), rod_N=round(f_rod, 4), pad_N=round(f_pad, 4),
        held=int(held),
    )
    rows.append(row)
    body_traj.append(bq.copy())
    if step_i % 25 == 0 or step_i == n_steps - 1:
        print(f't={row["time_s"]:4.2f} {phase:8s} lift={row["lift_mm"]:+6.2f}mm rxy=({row["rod_dx_mm"]:+5.2f},{row["rod_dy_mm"]:+5.2f}) d={row["depth_mm"]:5.2f} g={row["gap_mm"]:+5.2f} tilt={row["tilt_deg"]:4.1f} F=(th:{f_th:.2f},ix:{f_ix:.2f},ot:{f_other:.2f},rd:{f_rod:.2f})', flush=True)

# 8x interpolated clearance check (exact report10.py outer-sphere + axial-extent filter)
min_interp_gap = 1e9
n_overlap_samples = 0
for i in range(len(bead_poses) - 1):
    p0, p1 = bead_poses[i], bead_poses[i + 1]
    slerp = Slerp([0.0, 1.0], R.from_quat([p0[3:], p1[3:]]))
    for k in range(8):
        u = k / 8.0
        pos = (1.0 - u) * p0[:3] + u * p1[:3]
        quat = slerp(u).as_quat()
        if np.linalg.norm(pos[:2] - ROD_XY) > np.hypot(0.010, H) + RAD:
            continue
        rot = R.from_quat(quat).inv()
        dv = rot.apply([0.0, 0.0, 1.0])
        tip = rot.apply(np.r_[ROD_XY, ZT] - pos)
        foot = tip - (ZT - ZB) * dv
        extent = RAD * np.linalg.norm(dv[:2])
        if max(tip[2], foot[2]) + extent < -H or min(tip[2], foot[2]) - extent > H:
            continue
        n_overlap_samples += 1
        g = measure(np.concatenate([pos, quat]))[1]
        if g < min_interp_gap:
            min_interp_gap = g
if n_overlap_samples == 0:
    min_interp_gap = -1.0

finite = bool(np.isfinite(np.array(body_traj)).all())
max_lift = max(r['lift_mm'] for r in rows)
end = rows[-1]
max_other = max(r['other_N'] for r in rows)
summary = dict(
    tag=tag, wall_s=round(time.perf_counter() - t0_wall, 1),
    indent_mm=indent_mm, open_mm=open_mm, cap_th=cap_th, cap_ix=cap_ix, mu=mu_val,
    lift_z=lift_z, thread_z=thread_z, rod_dx=rod_dx, rod_dy=rod_dy,
    finite=finite, max_lift_mm=max_lift,
    end_depth_mm=end['depth_mm'], end_gap_mm=end['gap_mm'], end_tilt_deg=end['tilt_deg'],
    end_held=bool(end['held']), end_thumb_N=end['thumb_N'], end_index_N=end['index_N'],
    end_rod_dx_mm=end['rod_dx_mm'], end_rod_dy_mm=end['rod_dy_mm'],
    max_other_N=max_other, min_interp_gap_mm=round(min_interp_gap, 4),
    passed=bool(finite and max_lift > 10.0 and end['held'] and end['depth_mm'] >= 10.0 and min_interp_gap > 0.0),
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
with (OUT_DIR / f'{tag}.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
np.savez_compressed(OUT_DIR / f'{tag}_traj.npz', body_q=np.array(body_traj, dtype=np.float32), body_names=np.array(h.body_names))
(OUT_DIR / f'{tag}_summary.json').write_text(json.dumps(summary, indent=2))
print('SUMMARY:', json.dumps(summary, indent=2), flush=True)

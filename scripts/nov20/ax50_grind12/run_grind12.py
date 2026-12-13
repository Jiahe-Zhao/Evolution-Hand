"""Run AX50 RigidTactile Scene 12 reciprocating grinding (3 cycles / 6 strokes, force-feedback wrist-Z)."""
import csv
import json
import os
import time
from pathlib import Path
import numpy as np
import warp as wp
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from grind_runtime import create_grind_hand, read_stone_metrics, OUT_DIR, STONE_INIT_POS, GRIP_LOCAL
import newton

t0_wall = time.perf_counter()
tag = os.environ.get('TAG', 'grind_v1')
roll_deg = float(os.environ.get('ROLL_DEG', '25.0'))
indent_mm = float(os.environ.get('INDENT_MM', '3.4'))
open_mm = float(os.environ.get('OPEN_MM', '4.5'))
cap_th = float(os.environ.get('CAP_TH', '0.85'))
cap_ix = float(os.environ.get('CAP_IX', '0.70'))
z_app = float(os.environ.get('Z_APP', '0.035'))
dx_grasp = float(os.environ.get('DX_GRASP', '-0.0020'))
dy_grasp = float(os.environ.get('DY_GRASP', '0.0000'))
dz_grasp = float(os.environ.get('DZ_GRASP', '0.0010'))
fn_target = float(os.environ.get('FN_TARGET', '2.0'))
z_gain = float(os.environ.get('Z_GAIN', '0.00035'))
stroke_amp = float(os.environ.get('STROKE_AMP', '0.066'))
t_stroke = float(os.environ.get('T_STROKE', '1.10'))
GRIP_HALF_W = 0.0074  # 14.8 mm grip ellipsoid width / 2

RIGID_ASSETS = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file()) / 'assets/rigid_pebble_1130'
cand = json.loads((RIGID_ASSETS / 'candidate.json').read_text())
anti = json.loads((RIGID_ASSETS / 'antipodal_com0_left.json').read_text())
q_anti = np.array(anti['q'], dtype=float)
lp_th = np.array(anti['pad_local'][0], dtype=float)
lp_ix = np.array(anti['pad_local'][1], dtype=float)
ln_th = np.array(anti['pad_normal_local'][0], dtype=float); ln_th /= np.linalg.norm(ln_th)
ln_ix = np.array(anti['pad_normal_local'][1], dtype=float); ln_ix /= np.linalg.norm(ln_ix)

def compute_mount():
    base_pos = np.array(cand['position'], dtype=float) + np.array([0.0, 0.0, 0.05])
    base_quat = np.array(cand['orientation'], dtype=float)
    tmp = create_grind_hand(position=base_pos.tolist(), orientation=base_quat.tolist(), device='cuda:0')
    q = tmp.state.joint_q.numpy().copy()
    q[tmp.action_indices] = q_anti * tmp.signs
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
    i_palm = tmp.body_names.index('link_0_0')
    p_th0 = bq[i_th, :3] + R.from_quat(bq[i_th, 3:]).apply(lp_th)
    p_ix0 = bq[i_ix, :3] + R.from_quat(bq[i_ix, 3:]).apply(lp_ix)
    mid0 = 0.5 * (p_th0 + p_ix0)
    v0 = p_th0 - p_ix0; v0 /= np.linalg.norm(v0)
    # Thumb outer (-Y), Index inner (+Y) across stone grip narrow axis
    target_v = np.array([0.0, -1.0, 0.0])
    axis = np.cross(v0, target_v); axis /= max(1e-12, np.linalg.norm(axis))
    angle = np.arccos(np.clip(np.dot(v0, target_v), -1.0, 1.0))
    rt = R.from_rotvec(np.deg2rad(roll_deg) * target_v) * R.from_rotvec(angle * axis)
    palm_pos0 = bq[i_palm, :3]
    palm_rot0 = R.from_quat(bq[i_palm, 3:])
    pinch_center = STONE_INIT_POS + GRIP_LOCAL + np.array([dx_grasp, dy_grasp, dz_grasp])
    target_mount = pinch_center + rt.apply(palm_pos0 - mid0)
    rot_mount = rt * palm_rot0
    return target_mount, rot_mount, pinch_center, target_v

target_mount, rot_mount, pinch_center0, target_v = compute_mount()
MOUNT_POS = target_mount + np.array([0.0, 0.0, z_app])
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()
MOUNT_OFF = target_mount - pinch_center0

h = create_grind_hand(position=MOUNT_POS.tolist(), orientation=QUAT, device='cuda:0')
n_dof = len(h.action_names)

caps = h.caps.numpy()
finger_idx_th = [22, 23, 24, 25, 26]
finger_idx_ix = [6, 7, 8, 9]
for k in finger_idx_th:
    caps[h.action_indices[k]] = cap_th
for k in finger_idx_ix:
    caps[h.action_indices[k]] = cap_ix
h.caps.assign(caps)

# MuJoCo FK solver for antipodal finger poses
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
    return (
        mj_d.xpos[mj_th_id] + r_th @ lp_th,
        mj_d.xpos[mj_ix_id] + r_ix @ lp_ix,
        r_th @ ln_th,
        r_ix @ ln_ix,
    )

base_action = np.zeros(n_dof, dtype=float)
base_action[6:27] = q_anti[6:27].copy()
for k in (10, 14, 18):
    base_action[k] = -0.16
    base_action[k + 1:k + 4] = [0.45, 0.55, 0.45]

base_at_grasp = base_action.copy()
base_at_grasp[:3] = R_MOUNT.T @ (target_mount - MOUNT_POS)
active_idx = np.array(finger_idx_ix + finger_idx_th, dtype=int)
lo_f = h.action_lower[active_idx]; hi_f = h.action_upper[active_idx]

def solve_antipodal(half_gap_m, seed_action):
    des_th = pinch_center0 + half_gap_m * target_v
    des_ix = pinch_center0 - half_gap_m * target_v
    des_nth = -target_v; des_nix = target_v
    x0 = np.clip(seed_action[active_idx], lo_f + 1e-6, hi_f - 1e-6)
    def res_fn(x):
        a = seed_action.copy(); a[active_idx] = x
        pth, pix, nth, nix = pad_fk(a)
        return np.r_[100.0 * (pth - des_th), 100.0 * (pix - des_ix), 0.35 * (nth - des_nth), 0.35 * (nix - des_nix), 0.02 * (x - x0)]
    sol = least_squares(res_fn, x0, bounds=(lo_f, hi_f), max_nfev=120)
    out = seed_action.copy(); out[active_idx] = sol.x
    return out

pose_touch_full = solve_antipodal(GRIP_HALF_W, base_at_grasp)
pose_open_full = solve_antipodal(GRIP_HALF_W + open_mm * 1e-3, pose_touch_full)
pose_pinch_full = solve_antipodal(GRIP_HALF_W - indent_mm * 1e-3, pose_touch_full)
pose_open = pose_open_full.copy(); pose_open[:6] = 0.0
pose_pinch = pose_pinch_full.copy(); pose_pinch[:6] = 0.0

smooth = lambda u: float(np.clip(u, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(u, 0.0, 1.0)))

dt_ctrl = 0.01  # 100 Hz control & logging
t_start = 1.40
t_end_grind = t_start + 6.0 * t_stroke
total_time = t_end_grind + 0.20
n_steps = int(round(total_time / dt_ctrl))

zadj = 0.0
fc_filt = 1.4
prev_x = float(STONE_INIT_POS[0])
rows = []
body_traj = []

for step_i in range(n_steps):
    t = step_i * dt_ctrl
    p_des = pinch_center0.copy()
    if t < 0.30:
        u = smooth(t / 0.30)
        target = pose_open * u
        p_des[2] = pinch_center0[2] + z_app
        phase = 'preshape'
    elif t < 0.70:
        u = smooth((t - 0.30) / 0.40)
        target = pose_open.copy()
        p_des[2] = pinch_center0[2] + z_app * (1.0 - u)
        phase = 'approach'
    elif t < 1.05:
        u = smooth((t - 0.70) / 0.35)
        target = (1.0 - u) * pose_open + u * pose_pinch
        phase = 'pinch'
    elif t < t_start:
        target = pose_pinch.copy()
        zadj = float(np.clip(zadj + z_gain * (fc_filt - fn_target), -0.012, 0.008))
        p_des[2] += zadj
        phase = 'settle'
    elif t <= t_end_grind:
        target = pose_pinch.copy()
        zadj = float(np.clip(zadj + z_gain * (fc_filt - fn_target), -0.012, 0.008))
        s_phase = (t - t_start) / t_stroke  # 0..6
        p_des[0] = pinch_center0[0] + 0.5 * stroke_amp * (1.0 - np.cos(np.pi * s_phase))
        p_des[2] += zadj
        phase = f'stroke{min(6, int(s_phase) + 1)}'
    else:
        target = pose_pinch.copy()
        zadj = float(np.clip(zadj + z_gain * (fc_filt - fn_target), -0.012, 0.008))
        p_des[2] += zadj
        phase = 'hold'

    target[:3] = R_MOUNT.T @ (p_des + MOUNT_OFF - MOUNT_POS)
    target[3:6] = 0.0
    target = np.clip(target, h.action_lower, h.action_upper)
    h.set_targets(target)
    h.advance(dt_ctrl)

    m = read_stone_metrics(h)
    fc_filt = 0.7 * fc_filt + 0.3 * m['total_N']
    cur_x = float(m['pose'][0])
    vx = (cur_x - prev_x) / dt_ctrl
    prev_x = cur_x

    ok = (
        m['held']
        and (0.5 <= m['total_N'] <= 5.0)
        and (m['fore_N'] > 0.01)
        and (m['aft_N'] > 0.01)
        and (m['hull_mm2'] >= 10.0)
    )
    row = dict(
        time_s=round(t + dt_ctrl, 3), phase=phase,
        stone_x_mm=round(cur_x * 1000.0, 3), stone_y_mm=round(m['pose'][1] * 1000.0, 3),
        stone_z_mm=round(m['pose'][2] * 1000.0, 3), vx_mm_s=round(vx * 1000.0, 2),
        normal_N=round(m['total_N'], 4), fore_N=round(m['fore_N'], 4), aft_N=round(m['aft_N'], 4),
        hull_mm2=round(m['hull_mm2'], 1), tilt_deg=round(m['tilt_deg'], 4),
        edge_delta_mm=round(m['edge_delta_mm'], 4),
        held=int(m['held']), thumb_N=round(m['thumb_N'], 3), long_N=round(m['long_N'], 3),
        hand_bed_N=round(m['hand_bed_N'], 4),
        tan_fx=round(m['tan_fx'], 4), tan_mag=round(m['tan_mag'], 4),
        zadj_mm=round(zadj * 1000.0, 3), eligible=int(ok),
    )
    rows.append(row)
    body_traj.append(h.state.body_q.numpy().copy())
    if step_i % 55 == 0 or step_i == n_steps - 1:
        print(f't={row["time_s"]:4.2f} {phase:8s} x={row["stone_x_mm"]:+6.1f}mm Fn={row["normal_N"]:4.2f}N ({row["fore_N"]:.2f}/{row["aft_N"]:.2f}) hull={row["hull_mm2"]:6.0f} tilt={row["tilt_deg"]:.2f} held={row["held"]} ok={row["eligible"]} zadj={row["zadj_mm"]:+5.2f}mm', flush=True)

# Exact score12.py / report12.py assessment
xs = np.array([r['stone_x_mm'] / 1000.0 for r in rows])
ok_arr = np.array([bool(r['eligible']) for r in rows])
held_arr = np.array([bool(r['held']) for r in rows])
fn_arr = np.array([r['normal_N'] for r in rows])
fore_arr = np.array([r['fore_N'] for r in rows])
aft_arr = np.array([r['aft_N'] for r in rows])
hull_arr = np.array([r['hull_mm2'] for r in rows])
tilt_arr = np.array([r['tilt_deg'] for r in rows])
edge_arr = np.array([r['edge_delta_mm'] for r in rows])
vx_arr = np.array([r['vx_mm_s'] / 1000.0 for r in rows])
tfx_arr = np.array([r['tan_fx'] for r in rows])
tmag_arr = np.array([r['tan_mag'] for r in rows])

hz = int(round(1.0 / dt_ctrl))
i_start = int(round(t_start * hz))
T_i = int(round(t_stroke * hz))
ts_idx = [i_start]
for j in range(1, 7):
    k = i_start + j * T_i
    lo_s = max(0, k - int(0.15 * hz))
    hi_s = min(len(xs), k + int(0.15 * hz) + 1)
    ids = np.arange(lo_s, hi_s)
    ts_idx.append(int(ids[np.argmax(xs[ids] * ((-1) ** (j - 1)))]))

stroke_mm = []
actual_mm = []
for j, (lo, hi) in enumerate(zip(ts_idx, ts_idx[1:])):
    m_seg = ok_arr[lo:hi + 1]
    y_seg = xs[lo:hi + 1] * ((-1) ** j)
    forward = np.diff(np.maximum.accumulate(y_seg)) * 1000.0
    good = m_seg[:-1] & m_seg[1:]
    stroke_mm.append(round(float(forward[good].sum()), 2))
    actual_mm.append(round(float((y_seg[-1] - y_seg[0]) * 1000.0), 2))

# 5 internal reversal windows (+-50 ms = +-5 samples at 100 Hz)
win_half = int(round(0.05 * hz))
turn_ok_all = True
turn_max_tilt = 0.0
turn_max_edge = 0.0
turn_min_half = 1e9
turn_min_hull = 1e9
turn_zero_load = 0
turn_one_end = 0
for k in ts_idx[1:-1]:
    sl = slice(max(0, k - win_half), min(len(xs), k + win_half + 1))
    if not ok_arr[sl].all():
        turn_ok_all = False
    turn_max_tilt = max(turn_max_tilt, float(tilt_arr[sl].max()))
    turn_max_edge = max(turn_max_edge, float(edge_arr[sl].max()))
    turn_min_half = min(turn_min_half, float(np.minimum(fore_arr[sl], aft_arr[sl]).min()))
    turn_min_hull = min(turn_min_hull, float(hull_arr[sl].min()))
    turn_zero_load += int((fn_arr[sl] < 0.001).sum())
    turn_one_end += int(((fore_arr[sl] <= 0.01) | (aft_arr[sl] <= 0.01)).sum())

grind_sl = slice(ts_idx[0], ts_idx[-1] + 1)
hold_fraction = float(held_arr[grind_sl].mean())
eligible_fraction = float(ok_arr[grind_sl].mean())
zero_load_s = float((fn_arr[grind_sl] < 0.001).sum() * dt_ctrl)
eff_fn = fn_arr[grind_sl][ok_arr[grind_sl]]
eff_min_N = float(eff_fn.min()) if len(eff_fn) else 0.0
eff_max_N = float(eff_fn.max()) if len(eff_fn) else 0.0

# Tangential friction audit
moving = ok_arr[grind_sl] & (np.abs(vx_arr[grind_sl]) > 0.005)
oppose_frac = float((tfx_arr[grind_sl][moving] * vx_arr[grind_sl][moving] < 0).mean()) if moving.any() else 0.0
median_tan_N = float(np.median(tmag_arr[grind_sl][moving])) if moving.any() else 0.0
dissipation_J = float(np.sum(np.maximum(0.0, -tfx_arr[grind_sl] * vx_arr[grind_sl]) * dt_ctrl))

finite = bool(np.isfinite(np.array(body_traj)).all())
max_hand_bed = max(r['hand_bed_N'] for r in rows)
passed = bool(
    finite
    and len(stroke_mm) == 6
    and min(stroke_mm) >= 30.0
    and hold_fraction == 1.0
    and turn_ok_all
    and turn_zero_load == 0
    and turn_one_end == 0
)

summary = dict(
    tag=tag, wall_s=round(time.perf_counter() - t0_wall, 1),
    roll_deg=roll_deg, indent_mm=indent_mm, dx_grasp=dx_grasp, dz_grasp=dz_grasp,
    fn_target=fn_target, stroke_amp=stroke_amp, t_stroke=t_stroke,
    finite=finite, stroke_mm=stroke_mm, actual_mm=actual_mm,
    min_stroke_mm=min(stroke_mm), hold_fraction=hold_fraction,
    eligible_fraction=round(eligible_fraction, 4), zero_load_s=round(zero_load_s, 4),
    effective_N=[round(eff_min_N, 3), round(eff_max_N, 3)],
    turn_ok_all=turn_ok_all, turn_max_tilt_deg=round(turn_max_tilt, 3),
    turn_max_edge_delta_mm=round(turn_max_edge, 3), turn_min_half_N=round(turn_min_half, 3),
    turn_min_hull_mm2=round(turn_min_hull, 1), turn_zero_load=turn_zero_load,
    turn_one_end=turn_one_end, max_hand_bed_N=round(max_hand_bed, 4),
    friction_oppose_fraction=round(oppose_frac, 4), median_tan_N=round(median_tan_N, 3),
    dissipation_J=round(dissipation_J, 4), passed=passed,
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
with (OUT_DIR / f'{tag}.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
np.savez_compressed(OUT_DIR / f'{tag}_traj.npz', body_q=np.array(body_traj, dtype=np.float32), body_names=np.array(h.body_names), ts_idx=np.array(ts_idx))
(OUT_DIR / f'{tag}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('SUMMARY:', json.dumps(summary, indent=2), flush=True)

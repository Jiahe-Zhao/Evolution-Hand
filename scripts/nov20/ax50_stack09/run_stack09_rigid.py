"""Run AX50 RigidTactile Scene 09 irregular stone stacking with 3-finger tripod precision grasp."""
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
from stack_rigid_runtime import create_stack_hand, read_stack_state, OUT_DIR, UPPER_INIT, UPPER_YAW, LOWER_INIT
import newton

t0_wall = time.perf_counter()
tag = os.environ.get('TAG', 'tripod_v2')
roll_deg = float(os.environ.get('ROLL_DEG', '20.0'))
indent_mm = float(os.environ.get('INDENT_MM', '3.0'))
open_mm = float(os.environ.get('OPEN_MM', '5.0'))
cap_th = float(os.environ.get('CAP_TH', '0.45'))
cap_ix = float(os.environ.get('CAP_IX', '0.25'))
z_app = float(os.environ.get('Z_APP', '0.035'))
lift_z = float(os.environ.get('LIFT_Z', '0.025'))
place_z = float(os.environ.get('PLACE_Z', '0.0274'))
dx_grasp = float(os.environ.get('DX_GRASP', '0.0000'))
dy_grasp = float(os.environ.get('DY_GRASP', '0.0000'))
dz_grasp = float(os.environ.get('DZ_GRASP', '0.0005'))
place_dx = float(os.environ.get('PLACE_DX', '0.0000'))
place_dy = float(os.environ.get('PLACE_DY', '0.0000'))
UPPER_HALF_W = 0.0060  # 12 mm narrow width / 2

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
    tmp = create_stack_hand(position=base_pos.tolist(), orientation=base_quat.tolist(), device='cuda:0')
    q = tmp.state.joint_q.numpy().copy()
    q[tmp.action_indices] = q_anti * tmp.signs
    for k in (14, 18):
        q[tmp.action_indices[k]] = -0.16 * tmp.signs[k]
        for j, val in zip((1, 2, 3), (0.55, 0.65, 0.55)):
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
    target_v = np.array([np.sin(UPPER_YAW), -np.cos(UPPER_YAW), 0.0])  # thumb outer (-Y)
    long_v = np.array([np.cos(UPPER_YAW), np.sin(UPPER_YAW), 0.0])     # along 20mm stone
    axis = np.cross(v0, target_v); axis /= max(1e-12, np.linalg.norm(axis))
    angle = np.arccos(np.clip(np.dot(v0, target_v), -1.0, 1.0))
    rt = R.from_rotvec(np.deg2rad(roll_deg) * target_v) * R.from_rotvec(angle * axis)
    palm_pos0 = bq[i_palm, :3]
    palm_rot0 = R.from_quat(bq[i_palm, 3:])
    pinch_center = UPPER_INIT + np.array([dx_grasp, dy_grasp, dz_grasp])
    target_mount = pinch_center + rt.apply(palm_pos0 - mid0)
    rot_mount = rt * palm_rot0
    return target_mount, rot_mount, pinch_center, target_v, long_v

target_mount, rot_mount, pinch_center0, target_v, long_v = compute_mount()
MOUNT_POS = target_mount + np.array([0.0, 0.0, z_app])
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()
MOUNT_OFF = target_mount - pinch_center0

h = create_stack_hand(position=MOUNT_POS.tolist(), orientation=QUAT, device='cuda:0')
n_dof = len(h.action_names)

caps = h.caps.numpy()
finger_idx_th = [22, 23, 24, 25, 26]
finger_idx_ix = [6, 7, 8, 9]
finger_idx_md = [10, 11, 12, 13]
for k in finger_idx_th:
    caps[h.action_indices[k]] = cap_th
for k in finger_idx_ix + finger_idx_md:
    caps[h.action_indices[k]] = cap_ix
h.caps.assign(caps)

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
    j_map.append((int(h.model.joint_q_start.numpy()[j]), int(mj_m.jnt_qposadr[mid]), n))

ids = {nm: [i for i in range(mj_m.nbody) if mj_m.body(i).name.endswith(nm)][0] for nm in ('link_1_2', 'link_2_3', 'link_3_3')}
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
    r_th = mj_d.xmat[ids['link_1_2']].reshape(3, 3)
    r_ix = mj_d.xmat[ids['link_2_3']].reshape(3, 3)
    r_md = mj_d.xmat[ids['link_3_3']].reshape(3, 3)
    return (
        mj_d.xpos[ids['link_1_2']] + r_th @ lp_th,
        mj_d.xpos[ids['link_2_3']] + r_ix @ lp_ix,
        mj_d.xpos[ids['link_3_3']] + r_md @ lp_ix,
        r_th @ ln_th,
        r_ix @ ln_ix,
        r_md @ ln_ix,
    )

base_action = np.zeros(n_dof, dtype=float)
base_action[6:27] = q_anti[6:27].copy()
for k in (14, 18):
    base_action[k] = -0.16
    base_action[k + 1:k + 4] = [0.55, 0.65, 0.55]

base_at_grasp = base_action.copy()
base_at_grasp[:3] = R_MOUNT.T @ (target_mount - MOUNT_POS)
active_idx = np.array([0, 1, 2] + finger_idx_ix + finger_idx_md + finger_idx_th, dtype=int)
lo_f = h.action_lower[active_idx]; hi_f = h.action_upper[active_idx]

def solve_tripod(half_gap_m, seed_action, n_w=0.20):
    # Thumb centered on -Y; index at +5mm and middle at -7mm along 20mm stone on +Y!
    des_th = pinch_center0 + half_gap_m * target_v - 0.001 * long_v
    des_ix = pinch_center0 - half_gap_m * target_v + 0.004 * long_v
    des_md = pinch_center0 - (half_gap_m - 0.0018) * target_v - 0.007 * long_v
    des_nth = -target_v + np.array([0.0, 0.0, 0.10]); des_nth /= np.linalg.norm(des_nth)
    des_nix = target_v + np.array([0.0, 0.0, 0.10]); des_nix /= np.linalg.norm(des_nix)
    x0 = np.clip(seed_action[active_idx], lo_f + 1e-6, hi_f - 1e-6)
    def res_fn(x):
        a = seed_action.copy(); a[active_idx] = x
        pth, pix, pmd, nth, nix, nmd = pad_fk(a)
        return np.r_[
            100.0 * (pth - des_th),
            100.0 * (pix - des_ix),
            100.0 * (pmd - des_md),
            n_w * (nth - des_nth),
            n_w * (nix - des_nix),
            n_w * (nmd - des_nix),
            0.01 * (x - x0),
        ]
    sol = least_squares(res_fn, x0, bounds=(lo_f, hi_f), max_nfev=200)
    out = seed_action.copy(); out[active_idx] = sol.x
    pth, pix, pmd, nth, nix, nmd = pad_fk(out)
    print(f'  tripod half_gap={half_gap_m*1000:.1f}mm errs(mm)=({np.linalg.norm(pth-des_th)*1000:.2f},{np.linalg.norm(pix-des_ix)*1000:.2f},{np.linalg.norm(pmd-des_md)*1000:.2f}) nz=({nth[2]:+.2f},{nix[2]:+.2f},{nmd[2]:+.2f})', flush=True)
    return out

pose_touch_full = solve_tripod(UPPER_HALF_W, base_at_grasp, n_w=0.20)
pose_open_full = solve_tripod(UPPER_HALF_W + open_mm * 1e-3, pose_touch_full, n_w=0.25)
pose_pinch_full = solve_tripod(UPPER_HALF_W - indent_mm * 1e-3, pose_touch_full, n_w=0.50)
pose_tight_full = solve_tripod(UPPER_HALF_W - (indent_mm + 1.8) * 1e-3, pose_pinch_full, n_w=0.35)
w_off_open = R_MOUNT @ (pose_open_full[:3] - base_at_grasp[:3])
w_off_pinch = R_MOUNT @ (pose_pinch_full[:3] - base_at_grasp[:3])
w_off_tight = R_MOUNT @ (pose_tight_full[:3] - base_at_grasp[:3])
pose_open = pose_open_full.copy(); pose_open[:6] = 0.0
pose_pinch = pose_pinch_full.copy(); pose_pinch[:6] = 0.0
pose_tight = pose_tight_full.copy(); pose_tight[:6] = 0.0

smooth = lambda u: float(np.clip(u, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(u, 0.0, 1.0)))
PLACE_XY = LOWER_INIT[:2] + np.array([place_dx, place_dy])

dt_ctrl = 0.01
total_time = 4.60
n_steps = int(round(total_time / dt_ctrl))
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
    elif t < 1.25:
        target = pose_pinch.copy()
        phase = 'clamp'
    elif t < 1.75:
        u = smooth((t - 1.25) / 0.50)
        ut = smooth((t - 1.32) / 0.28)
        target = (1.0 - ut) * pose_pinch + ut * pose_tight
        p_des[2] = pinch_center0[2] + lift_z * u
        phase = 'lift'
    elif t < 2.35:
        u = smooth((t - 1.75) / 0.60)
        target = pose_tight.copy()
        p_des[0] = (1.0 - u) * pinch_center0[0] + u * PLACE_XY[0]
        p_des[1] = (1.0 - u) * pinch_center0[1] + u * PLACE_XY[1]
        p_des[2] = pinch_center0[2] + lift_z
        phase = 'move'
    elif t < 2.85:
        u = smooth((t - 2.35) / 0.50)
        target = pose_tight.copy()
        p_des[0] = PLACE_XY[0]
        p_des[1] = PLACE_XY[1]
        p_des[2] = (1.0 - u) * (pinch_center0[2] + lift_z) + u * (place_z + dz_grasp)
        phase = 'place'
    elif t < 3.15:
        u = smooth((t - 2.85) / 0.30)
        target = (1.0 - u) * pose_tight + u * pose_open
        p_des[0] = PLACE_XY[0]
        p_des[1] = PLACE_XY[1]
        p_des[2] = place_z + dz_grasp
        phase = 'release'
    elif t < 3.45:
        u = smooth((t - 3.15) / 0.30)
        target = pose_open.copy()
        p_des[0] = PLACE_XY[0]
        p_des[1] = PLACE_XY[1]
        p_des[2] = (place_z + dz_grasp) + 0.035 * u
        phase = 'retreat'
    else:
        target = pose_open.copy()
        p_des[0] = PLACE_XY[0]
        p_des[1] = PLACE_XY[1]
        p_des[2] = (place_z + dz_grasp) + 0.035
        phase = 'settle'

    w_blend = 0.0 if phase in ('preshape', 'approach', 'retreat', 'settle') else (u if phase == 'pinch' else (1.0 - u if phase == 'release' else 1.0))
    p_des = p_des + (1.0 - w_blend) * w_off_open + w_blend * w_off_pinch
    target[:3] = R_MOUNT.T @ (p_des + MOUNT_OFF - MOUNT_POS)
    target[3:6] = 0.0
    target = np.clip(target, h.action_lower, h.action_upper)
    h.set_targets(target)
    h.advance(dt_ctrl)

    st = read_stack_state(h)
    row = dict(
        time_s=round(t + dt_ctrl, 3), phase=phase,
        up_x_mm=round(st['up'][0] * 1000, 3), up_y_mm=round(st['up'][1] * 1000, 3), up_z_mm=round(st['up'][2] * 1000, 3),
        lift_mm=round(st['lift_mm'], 3), rel_dz_mm=round(st['rel_dz_mm'], 3), rel_xy_mm=round(st['rel_xy_mm'], 3),
        tilt_deg=round(st['tilt_deg'], 3), lower_disp_mm=round(st['lower_disp_mm'], 3),
        f_th=round(st['f_th'], 4), f_ix=round(st['f_ix'], 4), f_other=round(st['f_other'], 4),
        f_hand_lo=round(st['f_hand_lo'], 4), f_ul=round(st['f_ul'], 4), f_u_env=round(st['f_u_env'], 4),
        hand_any=int(st['hand_any']), pinched=int(st['pinched']), ul_contact=int(st['ul_contact']),
        qualified=int(st['qualified']),
    )
    rows.append(row)
    body_traj.append(h.state.body_q.numpy().copy())
    if step_i % 35 == 0 or step_i == n_steps - 1:
        print(f't={row["time_s"]:4.2f} {phase:8s} lift={row["lift_mm"]:+6.2f} dz={row["rel_dz_mm"]:5.2f} xy={row["rel_xy_mm"]:5.2f} tilt={row["tilt_deg"]:4.1f} lo_d={row["lower_disp_mm"]:4.2f} F=(th:{st["f_th"]:.2f},ix:{st["f_ix"]:.2f},md:{st["f_other"]:.2f},ul:{st["f_ul"]:.3f}) q={row["qualified"]}', flush=True)

bq_arr = np.array(body_traj)
finite = bool(np.isfinite(bq_arr).all())
pinched_lifts = [r['lift_mm'] for r in rows if r['pinched'] == 1]
max_lift_mm = max(pinched_lifts) if pinched_lifts else 0.0
lower_max_mm = max(r['lower_disp_mm'] for r in rows)
hand_idx = [i for i, r in enumerate(rows) if r['hand_any'] == 1]
last_hand_s = round((hand_idx[-1] + 1) * dt_ctrl, 3) if hand_idx else 0.0
land_idx = [i for i, r in enumerate(rows) if r['pinched'] == 1 and r['ul_contact'] == 1]
land_s = round((land_idx[0] + 1) * dt_ctrl, 3) if land_idx else -1.0

end_streak = 0
for r in reversed(rows):
    if r['qualified'] == 1:
        end_streak += 1
    else:
        break
stable_s = round(end_streak * dt_ctrl, 3)

n1s = int(round(1.0 / dt_ctrl))
u_last = bq_arr[-n1s:, h.upper_body, :]
final_trans_mm = float(np.linalg.norm(u_last[:, :3] - u_last[0, :3], axis=1).max() * 1000.0)
final_ang_deg = float(np.rad2deg((R.from_quat(u_last[0, 3:]).inv() * R.from_quat(u_last[:, 3:])).magnitude()).max())
end = rows[-1]

passed = bool(
    finite
    and max_lift_mm > 10.0
    and land_s > 0.0 and land_s < last_hand_s
    and stable_s >= 1.0
    and lower_max_mm <= 10.0
    and final_trans_mm <= 1.0
    and final_ang_deg < 1.0
)

summary = dict(
    tag=tag, wall_s=round(time.perf_counter() - t0_wall, 1),
    roll_deg=roll_deg, indent_mm=indent_mm, dx_grasp=dx_grasp, dz_grasp=dz_grasp,
    place_z=place_z, place_dx=place_dx, place_dy=place_dy,
    finite=finite, max_lift_mm=round(max_lift_mm, 3),
    land_s=land_s, last_hand_s=last_hand_s, stable_s=stable_s,
    lower_max_mm=round(lower_max_mm, 3),
    end_tilt_deg=end['tilt_deg'], end_rel_dz_mm=end['rel_dz_mm'], end_rel_xy_mm=end['rel_xy_mm'],
    final_upper_trans_mm=round(final_trans_mm, 4), final_upper_ang_deg=round(final_ang_deg, 4),
    passed=passed,
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
with (OUT_DIR / f'{tag}.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
np.savez_compressed(OUT_DIR / f'{tag}_traj.npz', body_q=bq_arr.astype(np.float32), body_names=np.array(h.body_names))
(OUT_DIR / f'{tag}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('SUMMARY:', json.dumps(summary, indent=2), flush=True)

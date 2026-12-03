"""Run AX50 Scene 11 stone flake directional inlay (pick -> lift -> turn +28.65deg -> insert -> release -> hold)."""
import csv
import json
import os
import sys
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation as R
from inlay_runtime import InlayRuntime, ROOT, OUT_DIR, INIT_POS, INIT_YAW, SLOT_XY, SLOT_YAW, OUTLINE
import newton

tag = os.environ.get("TAG", "inlay_v1")
alpha_pinch = float(os.environ.get("ALPHA_PINCH", "1.39"))
alpha_carry = float(os.environ.get("ALPHA_CARRY", "1.45"))
roll_deg = float(os.environ.get("ROLL_DEG", "0.0"))
z_app = float(os.environ.get("Z_APP", "0.045"))
lift_z = float(os.environ.get("LIFT_Z", "0.024"))
drop_z = float(os.environ.get("DROP_Z", "0.0305"))
dx_grasp = float(os.environ.get("DX_GRASP", "-0.005"))
dy_grasp = float(os.environ.get("DY_GRASP", "0.002"))
dz_grasp = float(os.environ.get("DZ_GRASP", "-0.002"))

cand = json.loads((ROOT / "scripts/nov20/ax50_pebble07/candidates/pinch_candidate_v4.json").read_text())
base_hand = np.array(cand["joint_pose"], dtype=float)
lp_map = dict(zip(cand["terminal_bodies"], cand["local_points"]))
lp_th = np.array(lp_map["link_1_2"]); lp_ix = np.array(lp_map["link_2_3"])

def compute_mount():
    tmp = InlayRuntime(side="left", wrist="six_axis", position=cand["position"], orientation=cand["orientation"], gravity=(0, 0, -9.81), iterations=5)
    q = tmp.state.joint_q.numpy().copy()
    q[:27] = 0.0; q[6:27] = base_hand.copy()
    for b in (10, 14, 18): q[b] = -0.16; q[b + 1:b + 4] = 0.0
    qd = np.zeros_like(tmp.state.joint_qd.numpy())
    wp.copy(tmp.state.joint_q, wp.array(q, dtype=wp.float32, device=tmp.model.device))
    wp.copy(tmp.state.joint_qd, wp.array(qd, dtype=wp.float32, device=tmp.model.device))
    newton.eval_fk(tmp.model, tmp.state.joint_q, tmp.state.joint_qd, tmp.state)
    bq = tmp.state.body_q.numpy()
    i_th = tmp.body_names.index("link_1_2"); i_ix = tmp.body_names.index("link_2_3")
    p_th0 = bq[i_th, :3] + R.from_quat(bq[i_th, 3:]).apply(lp_th)
    p_ix0 = bq[i_ix, :3] + R.from_quat(bq[i_ix, 3:]).apply(lp_ix)
    mid0 = 0.5 * (p_th0 + p_ix0)
    v0 = p_th0 - p_ix0; v0 /= np.linalg.norm(v0)
    target_v = np.array([-np.sin(INIT_YAW), np.cos(INIT_YAW), 0.0])
    axis = np.cross(v0, target_v); axis /= np.linalg.norm(axis)
    angle = np.arccos(np.clip(np.dot(v0, target_v), -1.0, 1.0))
    rt = R.from_rotvec(np.deg2rad(roll_deg) * target_v) * R.from_rotvec(angle * axis)
    pinch_center = INIT_POS + np.array([dx_grasp, dy_grasp, dz_grasp])
    target_mount = pinch_center + rt.apply(np.array(cand["position"]) - mid0)
    rot_mount = rt * R.from_quat(cand["orientation"])
    return target_mount, rot_mount, pinch_center

target_mount, rot_mount, pinch_center0 = compute_mount()
MOUNT_POS = target_mount + np.array([0.0, 0.0, z_app])
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()
MOUNT_OFF = target_mount - pinch_center0  # vector from pinch center to mount at d_yaw=0

h = InlayRuntime(
    side="left",
    wrist="six_axis",
    position=MOUNT_POS.tolist(),
    orientation=QUAT,
    gravity=(0, 0, -9.81),
    iterations=100,
)
n_dof = len(h.action_names)

def make_pose(alpha):
    p = np.zeros(n_dof, dtype=float)
    p[6:27] = base_hand.copy()
    for b in (10, 14, 18):
        p[b] = -0.16
        p[b + 1:b + 4] = 0.0
    p[9] = np.clip(base_hand[3] - 0.65 * (1.0 - alpha), h.action_lower[9], h.action_upper[9])
    p[25] = np.clip(base_hand[19] - 0.50 * (1.0 - alpha), h.action_lower[25], h.action_upper[25])
    p[26] = np.clip(base_hand[20] - 0.25 * (1.0 - alpha), h.action_lower[26], h.action_upper[26])
    return p

pose_open = make_pose(0.25)  # gap ~46mm, clear of 12mm flake and wood slot
pose_pinch = make_pose(alpha_pinch)
pose_carry = make_pose(alpha_carry)
smooth = lambda u: float(np.clip(u, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(u, 0.0, 1.0)))

sb = h.model.shape_body.numpy()
total_time = 3.60
n_steps = int(round(total_time / 0.01))
DYAW_TOTAL = float(os.environ.get("DYAW_OVERRIDE", str(SLOT_YAW - INIT_YAW)))
DPITCH_TOTAL = float(os.environ.get("DPITCH", "-1.00"))
SLOT_TARGET = SLOT_XY + np.array([float(os.environ.get("SLOT_DX", "0.0")), float(os.environ.get("SLOT_DY", "0.0"))])

rows = []
contacts_log = []
body_traj = []
particle_traj = []
stop_reason = "completed"
lifted = False
turned = False
streak = 0
best_streak = 0

for step_i in range(n_steps):
    t = step_i * 0.01
    p_des = pinch_center0.copy()
    dyaw = 0.0
    dpitch = 0.0
    if t < 0.40:
        u = smooth(t / 0.40)
        target = pose_open * u
        p_des = pinch_center0 + np.array([0.0, 0.0, z_app])
        phase = "preshape"
    elif t < 0.75:
        u = smooth((t - 0.40) / 0.35)
        target = pose_open.copy()
        p_des = pinch_center0 + np.array([0.0, 0.0, z_app * (1.0 - u)])
        phase = "approach"
    elif t < 1.15:
        u_th = smooth((t - 0.75) / 0.28)
        u_ix = smooth((t - 0.87) / 0.28)
        target = pose_open.copy()
        target[6:10] = pose_open[6:10] + (pose_pinch[6:10] - pose_open[6:10]) * u_ix
        target[22:] = pose_open[22:] + (pose_pinch[22:] - pose_open[22:]) * u_th
        p_des = pinch_center0.copy()
        phase = "pinch"
    elif t < 1.30:
        target = pose_pinch.copy()
        p_des = pinch_center0.copy()
        phase = "clamp"
    elif t < 1.65:
        u = smooth((t - 1.30) / 0.35)
        target = pose_pinch + (pose_carry - pose_pinch) * u
        p_des = pinch_center0 + np.array([0.0, 0.0, lift_z * u])
        dpitch = DPITCH_TOTAL * 0.35 * u
        phase = "lift"
    elif t < 2.35:
        u = smooth((t - 1.65) / 0.70)
        target = pose_carry.copy()
        slot_p = SLOT_TARGET + R.from_euler("z", DYAW_TOTAL).apply(np.array([dx_grasp, dy_grasp, 0.0]))[:2]
        xy_cur = pinch_center0[:2] + (slot_p - pinch_center0[:2]) * u
        p_des = np.array([xy_cur[0], xy_cur[1], pinch_center0[2] + lift_z])
        dyaw = DYAW_TOTAL * u
        dpitch = DPITCH_TOTAL * (0.35 + 0.65 * u)
        phase = "turn_move"
    elif t < 2.70:
        u = smooth((t - 2.35) / 0.35)
        target = pose_carry.copy()
        z_cur = (pinch_center0[2] + lift_z) + (drop_z - (pinch_center0[2] + lift_z)) * u
        slot_p = SLOT_TARGET + R.from_euler("z", DYAW_TOTAL).apply(np.array([dx_grasp, dy_grasp, 0.0]))[:2]
        p_des = np.array([slot_p[0], slot_p[1], z_cur])
        dyaw = DYAW_TOTAL
        dpitch = DPITCH_TOTAL
        phase = "lower"
    elif t < 2.95:
        u = smooth((t - 2.70) / 0.25)
        target = pose_carry + (pose_open - pose_carry) * u
        slot_p = SLOT_TARGET + R.from_euler("z", DYAW_TOTAL).apply(np.array([dx_grasp, dy_grasp, 0.0]))[:2]
        p_des = np.array([slot_p[0], slot_p[1], drop_z + 0.025 * u])
        dyaw = DYAW_TOTAL
        dpitch = DPITCH_TOTAL
        phase = "release"
    else:
        target = pose_open.copy()
        slot_p = SLOT_TARGET + R.from_euler("z", DYAW_TOTAL).apply(np.array([dx_grasp, dy_grasp, 0.0]))[:2]
        p_des = np.array([slot_p[0], slot_p[1], drop_z + 0.025])
        dyaw = DYAW_TOTAL
        dpitch = DPITCH_TOTAL
        phase = "settle"

    # Apply counter-pitch around the pinch axis (flake local Y) then yaw around world Z
    pinch_axis0 = np.array([-np.sin(INIT_YAW), np.cos(INIT_YAW), 0.0])
    r_world = R.from_euler("z", dyaw) * R.from_rotvec(dpitch * pinch_axis0)
    mount_des = p_des + r_world.apply(MOUNT_OFF)
    d_world = mount_des - MOUNT_POS
    r_local = R.from_matrix(R_MOUNT.T @ r_world.as_matrix() @ R_MOUNT)
    target[0:3] = R_MOUNT.T @ d_world
    target[3:6] = r_local.as_euler("XYZ")
    target = np.clip(target, h.action_lower, h.action_upper)

    h.set_targets(target)
    h.advance(0.01, dt=0.00008 if (0.70 <= t <= 2.85) else 0.000125)

    q = h.state.joint_q.numpy()
    pq = h.state.particle_q.numpy()
    pv = h.state.particle_qd.numpy()
    bq = h.state.body_q.numpy()
    finite = bool(all(np.isfinite(x).all() for x in (q, pq, pv, bq)))
    soft_v = float(np.nanmax(np.linalg.norm(pv, axis=1)))

    pose = bq[h.item_body]
    if finite:
        rot = R.from_quat(pose[3:])
        ang = float(np.rad2deg((R.from_euler("z", SLOT_YAW).inv() * rot).magnitude()))
        pts = rot.apply(np.c_[OUTLINE, np.full(5, -0.004)]) + pose[:3]
        depth_mm = float((0.029 - max(pts[:, 2])) * 1000.0)
        xy_err_mm = float(np.linalg.norm(pose[:2] - SLOT_XY) * 1000.0)
    else:
        ang = depth_mm = xy_err_mm = float("nan")

    th_N = ix_N = oth_N = 0.0
    c_rig = h.rigid_observation
    nr = int(c_rig.rigid_contact_count.numpy()[0])
    s0 = c_rig.rigid_contact_shape0.numpy()[:nr]
    s1 = c_rig.rigid_contact_shape1.numpy()[:nr]
    ff = c_rig.force.numpy()[:nr, :3]
    nm = c_rig.rigid_contact_normal.numpy()[:nr]
    for j in range(nr):
        b0, b1 = int(sb[s0[j]]), int(sb[s1[j]])
        if h.item_body not in (b0, b1):
            continue
        other = b1 if b0 == h.item_body else b0
        if not (0 <= other < h.hand_body_count):
            continue
        fn = abs(float(np.dot(ff[j], nm[j])))
        if fn <= 1e-6:
            continue
        bn = h.body_names[other]
        if bn == "link_1_2":
            th_N += fn
        elif bn == "link_2_3":
            ix_N += fn
        else:
            oth_N += fn
        contacts_log.append([h.time, "rigid", bn, fn])

    c_soft = h.contacts
    ns = int(c_soft.soft_contact_count.numpy()[0])
    sh = c_soft.soft_contact_shape.numpy()[:ns]
    ii = c_soft.soft_contact_indices.numpy()[:ns]
    bb = c_soft.soft_contact_barycentric.numpy()[:ns]
    sff = h.out_f.numpy()[:ns]
    snm = c_soft.soft_contact_normal.numpy()[:ns]
    for j in range(ns):
        if int(sb[sh[j]]) != h.item_body:
            continue
        fn = abs(float(np.dot(sff[j], snm[j])))
        if fn <= 1e-6:
            continue
        weights = {}
        for pid, w in zip(ii[j], bb[j]):
            if w > 0 and 0 <= pid < h.real_count:
                reg = h.region_names[h.regions[pid]] if h.regions[pid] >= 0 else "other"
                weights[reg] = weights.get(reg, 0.0) + float(w)
        for reg, w in weights.items():
            fp = fn * w
            if reg == "thumb_distal":
                th_N += fp
            elif reg == "index_distal":
                ix_N += fp
            else:
                oth_N += fp
            contacts_log.append([h.time, "soft", reg, fp])

    hold = (th_N > 0.01) and (ix_N > 0.01)
    touch = (th_N + ix_N + oth_N) > 0.005
    if finite and hold and pose[2] > 0.0414:
        lifted = True
    if finite and lifted and hold and ang <= 10.0:
        turned = True
    seat = bool(finite and (ang <= 10.0) and (4.8 <= depth_mm <= 6.5) and (xy_err_mm < 2.0) and (not touch))
    streak = streak + 1 if seat else 0
    best_streak = max(best_streak, streak)

    rows.append([h.time, phase, *(pose[:3]*1000.0), ang, depth_mm, xy_err_mm, th_N, ix_N, oth_N, int(hold), int(touch), int(seat), finite, soft_v])
    body_traj.append(bq)
    particle_traj.append(pq[:h.real_count])

    if step_i % 20 == 0 or step_i == n_steps - 1:
        print(
            f"[{tag}] t={h.time:.2f}s {phase:9s} z={pose[2]*1000:5.1f}mm ang={ang:5.1f}d dep={depth_mm:+5.2f}mm xy={xy_err_mm:5.2f}mm "
            f"| th={th_N:.2f} ix={ix_N:.2f} oth={oth_N:.2f} seat={int(seat)} softv={soft_v:.2f}",
            flush=True,
        )
    if not finite or soft_v > 25.0:
        stop_reason = "nonfinite_or_runaway"
        break

np.savez_compressed(
    OUT_DIR / f"{tag}.npz",
    time=np.array([r[0] for r in rows]),
    body_q=np.array(body_traj),
    body_names=h.body_names_all,
    particles=np.array(particle_traj),
    tri=h.model.tri_indices.numpy(),
    ang_deg=np.array([r[5] for r in rows]),
    depth_mm=np.array([r[6] for r in rows]),
    xy_err_mm=np.array([r[7] for r in rows]),
)
with (OUT_DIR / f"{tag}_trace.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "phase", "x_mm", "y_mm", "z_mm", "ang_deg", "depth_mm", "xy_err_mm", "thumb_N", "index_N", "other_N", "hold", "touch", "seat", "finite", "max_soft_speed_m_s"])
    w.writerows(rows)
with (OUT_DIR / f"{tag}_contacts.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "type", "body_or_region", "normal_N"])
    w.writerows(contacts_log)

summary = {
    "tag": tag,
    "stop": stop_reason,
    "finite": bool(all(r[14] for r in rows)),
    "max_z_mm": round(float(np.nanmax([r[4] for r in rows])), 3),
    "pinched_lift": bool(lifted),
    "held_aligned": bool(turned),
    "end_angle_deg": round(float(rows[-1][5]), 3),
    "end_depth_mm": round(float(rows[-1][6]), 3),
    "end_xy_err_mm": round(float(rows[-1][7]), 3),
    "end_streak_s": round(streak * 0.01, 3),
    "best_streak_s": round(best_streak * 0.01, 3),
    "success": bool(all(r[14] for r in rows) and lifted and turned and streak >= 50),
}
(OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
print("SUMMARY:", json.dumps(summary), flush=True)

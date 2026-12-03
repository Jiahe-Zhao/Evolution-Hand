"""Run AX50 Scene 22 dual-ear snap clip extraction + landing placement."""
import csv
import json
import os
import sys
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation as R
from clip_runtime import ClipRuntime, ROOT, OUT_DIR, PLUG_ORIGIN
import newton

tag = os.environ.get("TAG", "hand")
alpha_sq = float(os.environ.get("ALPHA_SQUEEZE", "1.24"))
roll_deg = float(os.environ.get("ROLL_DEG", "-105.0"))
z_app = float(os.environ.get("Z_APP", "0.055"))
pull_z = float(os.environ.get("PULL_Z", "0.044"))
pull_dur = float(os.environ.get("PULL_DUR", "0.70"))
alpha_pull = float(os.environ.get("ALPHA_PULL", str(alpha_sq)))
place_x = float(os.environ.get("PLACE_X", "0.040"))
dx_off = float(os.environ.get("DX", "0.003"))
dz_off = float(os.environ.get("DZ", "-0.003"))

cand = json.loads((ROOT / "scripts/nov20/ax50_pebble07/candidates/pinch_candidate_v4.json").read_text())
base_hand = np.array(cand["joint_pose"], dtype=float)
lp_map = dict(zip(cand["terminal_bodies"], cand["local_points"]))
lp_th = np.array(lp_map["link_1_2"])
lp_ix = np.array(lp_map["link_2_3"])

# Compute exact Y-aligned mount pose via one quick FK pass on a temporary model
def compute_mount():
    tmp = ClipRuntime(side="left", wrist="six_axis", position=cand["position"], orientation=cand["orientation"], gravity=(0, 0, -9.81), iterations=5)
    q = tmp.state.joint_q.numpy().copy()
    q[:27] = 0.0
    q[6:27] = base_hand.copy()
    for b in (10, 14, 18):
        q[b] = -0.16; q[b + 1:b + 4] = 0.0
    qd = np.zeros_like(tmp.state.joint_qd.numpy())
    wp.copy(tmp.state.joint_q, wp.array(q, dtype=wp.float32, device=tmp.model.device))
    wp.copy(tmp.state.joint_qd, wp.array(qd, dtype=wp.float32, device=tmp.model.device))
    newton.eval_fk(tmp.model, tmp.state.joint_q, tmp.state.joint_qd, tmp.state)
    bq = tmp.state.body_q.numpy()
    i_th = tmp.body_names.index("link_1_2")
    i_ix = tmp.body_names.index("link_2_3")
    p_th0 = bq[i_th, :3] + R.from_quat(bq[i_th, 3:]).apply(lp_th)
    p_ix0 = bq[i_ix, :3] + R.from_quat(bq[i_ix, 3:]).apply(lp_ix)
    mid0 = 0.5 * (p_th0 + p_ix0)
    v0 = p_th0 - p_ix0; v0 /= np.linalg.norm(v0)
    target_v = np.array([0.0, 1.0, 0.0])
    axis = np.cross(v0, target_v)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(np.clip(np.dot(v0, target_v), -1.0, 1.0))
    rt = R.from_rotvec(np.deg2rad(roll_deg) * target_v) * R.from_rotvec(angle * axis)
    pinch_center = PLUG_ORIGIN + np.array([dx_off, 0.0, 0.001 + dz_off])
    target_mount = pinch_center + rt.apply(np.array(cand["position"]) - mid0)
    rot_mount = rt * R.from_quat(cand["orientation"])
    return target_mount, rot_mount

target_mount, rot_mount = compute_mount()
MOUNT_POS = (target_mount + np.array([0.0, 0.0, z_app])).tolist()
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()

h = ClipRuntime(
    side="left",
    wrist="six_axis",
    position=MOUNT_POS,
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

pose_open = make_pose(0.0)
pose_squeeze = make_pose(alpha_sq)
pose_pull = make_pose(alpha_pull)
smooth = lambda u: float(np.clip(u, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(u, 0.0, 1.0)))

sb = h.model.shape_body.numpy()
slabels = [str(x).rsplit("/", 1)[-1] for x in h.model.shape_label]
corners = np.array([[x, y, -0.045] for x in (-0.0068, 0.0068) for y in (-0.0081, 0.0081)])

# Schedule (total 2.80 s):
# 0.00..0.30 preshape (open fingers)
# 0.30..0.65 approach (descend -z_app straight down around ears)
# 0.65..1.05 squeeze (close thumb & index symmetrically onto ear0 & ear1 -> >2.05mm each)
# 1.05..1.75 pull_up (pull +pull_z straight up out of socket -> clear > 0mm)
# 1.75..2.10 move_tray (translate +place_x in +X over landing tray)
# 2.10..2.40 release (open fingers -> plug drops onto landing tray, ears spring back to 0)
# 2.40..2.80 settle (hold open >= 0.40s free contact, verify ears within +-0.2mm)
total_time = 2.25 + pull_dur
n_steps = int(round(total_time / 0.01))

rows = []
contacts_log = []
body_traj = []
particle_traj = []
stop_reason = "completed"

for step_i in range(n_steps):
    t = step_i * 0.01
    if t < 0.45:
        u = smooth(t / 0.45)
        target = pose_open * u
        d_world = np.zeros(3)
        phase = "preshape"
    elif t < 0.80:
        u = smooth((t - 0.45) / 0.35)
        target = pose_open.copy()
        d_world = np.array([0.0, 0.0, -z_app * u])
        phase = "approach"
    elif t < 1.20:
        u = smooth((t - 0.80) / 0.40)
        target = pose_open + (pose_squeeze - pose_open) * u
        d_world = np.array([0.0, 0.0, -z_app])
        phase = "squeeze"
    elif t < 1.20 + pull_dur:
        u = smooth((t - 1.20) / pull_dur)
        target = pose_squeeze + (pose_pull - pose_squeeze) * u
        d_world = np.array([0.0, 0.0, -z_app + pull_z * u])
        phase = "pull_up"
    elif t < 1.55 + pull_dur:
        u = smooth((t - (1.20 + pull_dur)) / 0.35)
        target = pose_pull.copy()
        d_world = np.array([place_x * u, 0.0, -z_app + pull_z])
        phase = "move_tray"
    elif t < 1.85 + pull_dur:
        u = smooth((t - (1.55 + pull_dur)) / 0.30)
        target = pose_pull + (pose_open - pose_pull) * u
        d_world = np.array([place_x, 0.0, -z_app + pull_z + 0.015 * u])
        phase = "release"
    else:
        target = pose_open.copy()
        d_world = np.array([place_x, 0.0, -z_app + pull_z + 0.015])
        phase = "settle"

    target[0:3] = R_MOUNT.T @ d_world
    target = np.clip(target, h.action_lower, h.action_upper)
    h.set_targets(target)
    h.advance(0.01, dt=0.00008 if (0.75 <= t <= 1.75 + pull_dur) else 0.000125)

    q = h.state.joint_q.numpy()
    pq = h.state.particle_q.numpy()
    pv = h.state.particle_qd.numpy()
    bq = h.state.body_q.numpy()
    finite = bool(all(np.isfinite(x).all() for x in (q, pq, pv, bq)))
    soft_v = float(np.nanmax(np.linalg.norm(pv, axis=1)))

    p_pos = bq[h.plug_body, :3]
    p_quat = bq[h.plug_body, 3:]
    disp_mm = (p_pos - PLUG_ORIGIN) * 1000.0
    L_mm = float(q[h.ear0_q_idx] * 1000.0)
    R_mm = float(q[h.ear1_q_idx] * 1000.0)
    clear_mm = float(((R.from_quat(p_quat).apply(corners) + p_pos)[:, 2].min() - PLUG_ORIGIN[2] + 0.0155) * 1000.0) if finite else float("nan")

    # Contact breakdown: ear0 (L, thumb target) & ear1 (R, index target) + hooks
    ld = np.zeros((2, 3), dtype=float)  # [ear0/ear1, thumb/index/other]
    hand_any_plug = 0.0

    c_rig = h.rigid_observation
    nr = int(c_rig.rigid_contact_count.numpy()[0])
    s0 = c_rig.rigid_contact_shape0.numpy()[:nr]
    s1 = c_rig.rigid_contact_shape1.numpy()[:nr]
    ff = c_rig.force.numpy()[:nr, :3]
    nm = c_rig.rigid_contact_normal.numpy()[:nr]
    for j in range(nr):
        b0, b1 = int(sb[s0[j]]), int(sb[s1[j]])
        fn = abs(float(np.dot(ff[j], nm[j])))
        if fn <= 1e-6:
            continue
        # Hand-vs-ear/plug rigid contact
        if (0 <= b0 < h.hand_body_count and b1 in (h.plug_body, h.ear0_body, h.ear1_body)) or (
            0 <= b1 < h.hand_body_count and b0 in (h.plug_body, h.ear0_body, h.ear1_body)
        ):
            hb = b0 if b0 < h.hand_body_count else b1
            ob = b1 if b0 < h.hand_body_count else b0
            hname = h.body_names[hb]
            hand_any_plug += fn
            if ob in (h.ear0_body, h.ear1_body):
                ei = 0 if ob == h.ear0_body else 1
                col = 0 if hname == "link_1_2" else (1 if hname == "link_2_3" else 2)
                ld[ei, col] += fn
                contacts_log.append([h.time, "rigid", ei, hname, fn])
            else:
                contacts_log.append([h.time, "rigid", -1, hname, fn])

    c_soft = h.contacts
    ns = int(c_soft.soft_contact_count.numpy()[0])
    sh = c_soft.soft_contact_shape.numpy()[:ns]
    ii = c_soft.soft_contact_indices.numpy()[:ns]
    bb = c_soft.soft_contact_barycentric.numpy()[:ns]
    sff = h.out_f.numpy()[:ns]
    snm = c_soft.soft_contact_normal.numpy()[:ns]
    for j in range(ns):
        ob = int(sb[sh[j]])
        if ob not in (h.plug_body, h.ear0_body, h.ear1_body):
            continue
        fn = abs(float(np.dot(sff[j], snm[j])))
        if fn <= 1e-6:
            continue
        hand_any_plug += fn
        weights = {}
        for pid, w in zip(ii[j], bb[j]):
            if w > 0 and 0 <= pid < h.real_count:
                reg = h.region_names[h.regions[pid]] if h.regions[pid] >= 0 else "other"
                weights[reg] = weights.get(reg, 0.0) + float(w)
        for reg, w in weights.items():
            fp = fn * w
            if ob in (h.ear0_body, h.ear1_body):
                ei = 0 if ob == h.ear0_body else 1
                col = 0 if reg == "thumb_distal" else (1 if reg == "index_distal" else 2)
                ld[ei, col] += fp
                contacts_log.append([h.time, "soft", ei, reg, fp])
            else:
                contacts_log.append([h.time, "soft", -1, reg, fp])

    rows.append([h.time, phase, *disp_mm, L_mm, R_mm, *ld.ravel(), clear_mm, hand_any_plug, finite, soft_v])
    body_traj.append(bq)
    particle_traj.append(pq[:h.real_count])

    if step_i % 20 == 0 or step_i == n_steps - 1:
        print(
            f"[{tag}] t={h.time:.2f}s {phase:9s} pull={disp_mm[2]:5.1f}mm clr={clear_mm:+5.1f}mm "
            f"L={L_mm:.2f} R={R_mm:.2f} | Lth={ld[0,0]:.2f} Rix={ld[1,1]:.2f} oth={ld[0,1]+ld[0,2]+ld[1,0]+ld[1,2]:.2f} softv={soft_v:.2f}",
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
    pull_mm=np.array([r[4] for r in rows]),
    L_mm=np.array([r[5] for r in rows]),
    R_mm=np.array([r[6] for r in rows]),
    clear_mm=np.array([r[13] for r in rows]),
)
with (OUT_DIR / f"{tag}_trace.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "phase", "x_mm", "y_mm", "pull_mm", "L_mm", "R_mm", "Lthumb_N", "Lindex_N", "Lother_N", "Rthumb_N", "Rindex_N", "Rother_N", "clear_mm", "hand_any_N", "finite", "max_soft_speed_m_s"])
    w.writerows(rows)
with (OUT_DIR / f"{tag}_contacts.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "type", "ear", "body_or_region", "normal_N"])
    w.writerows(contacts_log)

arr_t = np.array([r[0] for r in rows])
arr_pull = np.array([r[4] for r in rows])
arr_L = np.array([r[5] for r in rows])
arr_R = np.array([r[6] for r in rows])
arr_clr = np.array([r[13] for r in rows])
arr_any = np.array([r[14] for r in rows])
last_c = float(arr_t[arr_any > 0.01][-1]) if np.any(arr_any > 0.01) else 0.0
summary = {
    "tag": tag,
    "stop": stop_reason,
    "finite": bool(all(r[15] for r in rows)),
    "max_pull_mm": round(float(arr_pull.max()), 3),
    "max_clear_mm": round(float(np.nanmax(arr_clr)), 3),
    "max_L_mm": round(float(arr_L.max()), 3),
    "max_R_mm": round(float(arr_R.max()), 3),
    "end_L_mm": round(float(arr_L[-1]), 3),
    "end_R_mm": round(float(arr_R[-1]), 3),
    "last_contact_s": round(last_c, 3),
    "free_s": round(float(arr_t[-1] - last_c), 3),
    "end_pull_mm": round(float(arr_pull[-1]), 3),
    "end_x_mm": round(float(rows[-1][2]), 3),
}
(OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
print("SUMMARY:", json.dumps(summary), flush=True)

"""Run AX50 fruit-02 with physical hinged rigid stem + FK-calibrated opposed pinch."""
import csv
import json
import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from fruit_runtime import *

mode = sys.argv[1] if len(sys.argv) > 1 else "pick"
assert mode in ("pick", "tap"), f"Unknown mode: {mode}"
tag = os.environ.get("TAG", f"{mode}_phys15")
alpha_target = float(os.environ.get("ALPHA", "0.96"))
alpha_hold = float(os.environ.get("ALPHA_HOLD", "1.10"))
pull_z = float(os.environ.get("PULL_Z", "0.032"))
app_dist = float(os.environ.get("APP_DIST", "0.080"))
tip_hook = float(os.environ.get("TIP_HOOK", "0.16"))
mid_hook = float(os.environ.get("MID_HOOK", "0.10"))
th_hook = float(os.environ.get("TH_HOOK", "0.08"))
dy_off = float(os.environ.get("DY", "-0.006"))
dz_off = float(os.environ.get("DZ", "0.005"))
shift_yz = np.array([0.0, dy_off, dz_off])

cand = json.loads((ROOT / "scripts/nov20/ax50_pebble07/candidates/pinch_candidate_v4.json").read_text())
FRUIT_EQ = np.array([-0.093, 0.003, 0.0825], dtype=float)
Z_SHIFT = float(FRUIT_EQ[2]) - 0.0345

# Rotate candidate by +45 deg around world Z + 55 deg pitch so wrist is clear of stem/branch/floor
rz = R.from_euler("z", 45.0, degrees=True)
old_pos = np.array([cand["position"][0], cand["position"][1], cand["position"][2] + Z_SHIFT])
pos_yaw = FRUIT_EQ + rz.apply(old_pos - FRUIT_EQ)
d0 = pos_yaw - FRUIT_EQ; d0[2] = 0.0; d0 /= np.linalg.norm(d0)
pitch_axis = np.cross(np.array([0.0, 0.0, 1.0]), d0)
r_total = R.from_rotvec(np.deg2rad(55.0) * pitch_axis) * rz
target_mount = FRUIT_EQ + r_total.apply(old_pos - FRUIT_EQ)
rot_mount = r_total * R.from_quat(cand["orientation"])
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()

app_dir = target_mount - FRUIT_EQ
app_dir[2] = 0.0
app_dir = app_dir / np.linalg.norm(app_dir)

# Spawn 85mm back along app_dir; moving -0.085*app_dir lands EXACTLY on target_mount (mid_err=0mm)
MOUNT_POS = (target_mount + 0.085 * app_dir).tolist()

h = FruitRuntime(
    side="left",
    wrist="six_axis",
    position=MOUNT_POS,
    orientation=QUAT,
    gravity=(0, 0, -9.81),
    iterations=50,
)
h.vbd.prop_contact_ke = 250.0
h.vbd.prop_contact_kd = 0.60

i_palm = h.body_names.index("link_palm")
n_dof = len(h.action_names)
base_hand = np.array(cand["joint_pose"], dtype=float)

# Middle/ring/pinky straight & abducted (-0.16, 0, 0, 0) -> 51.6mm clear of fruit, zero interference!
def make_pose(alpha):
    p = np.zeros(n_dof, dtype=float)
    p[6:27] = base_hand.copy()
    for b in (10, 14, 18):
        p[b] = -0.16
        p[b + 1] = 0.0
        p[b + 2] = 0.0
        p[b + 3] = 0.0
    p[9] = max(h.action_lower[9], base_hand[3] - 0.65 * (1.0 - alpha))
    p[25] = max(h.action_lower[25], base_hand[19] - 0.50 * (1.0 - alpha))
    p[26] = max(h.action_lower[26], base_hand[20] - 0.25 * (1.0 - alpha))
    return p

pose_open = make_pose(0.0)
pose_pinch = make_pose(alpha_target)
pose_hold = make_pose(alpha_hold)
pose_tap = make_pose(0.84)  # gap ~25.8mm -> light touch without breaking 0.45N stem

def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)

sb = h.model.shape_body.numpy()
total_time = 2.45 if mode == "pick" else 1.50
n_steps = int(round(total_time / 0.01))
rows = []
contacts_log = []
body_traj = []
particle_traj = []
stop_reason = "completed"
break_t = None
break_demand = 0.0

for step_i in range(n_steps):
    t = step_i * 0.01
    if t < 0.40:
        u = smooth(t / 0.40)
        target = pose_open * u
        d_world = np.zeros(3)
        phase = "preshape"
    elif t < 0.80:
        u = smooth((t - 0.40) / 0.40)
        target = pose_open.copy()
        d_world = -app_dist * u * app_dir + shift_yz * u
        phase = "approach"
    elif t < 1.30:
        if mode == "tap":
            u_tap = smooth((t - 0.80) / 0.22) * (1.0 - smooth((t - 1.05) / 0.22))
            target = pose_open + (pose_tap - pose_open) * u_tap
            d_world = -app_dist * app_dir + shift_yz
            phase = "tap"
        else:
            u_th = smooth((t - 0.80) / 0.44)
            u_ix = smooth((t - 0.86) / 0.44)
            target = pose_open.copy()
            target[6:10] = pose_open[6:10] + (pose_pinch[6:10] - pose_open[6:10]) * u_ix
            target[22:] = pose_open[22:] + (pose_pinch[22:] - pose_open[22:]) * u_th
            d_world = -app_dist * app_dir + shift_yz
            phase = "pinch"
    elif mode == "pick" and t < 1.75:
        u = smooth((t - 1.30) / 0.45)
        u_sq = smooth((t - 1.30) / 0.25)
        target = pose_pinch + (pose_hold - pose_pinch) * u_sq
        d_world = -app_dist * app_dir + shift_yz + np.array([0.0, 0.0, -pull_z * u])
        phase = "pull_down"
    else:
        if mode == "pick":
            target = pose_hold.copy()
            d_world = -app_dist * app_dir + shift_yz + np.array([0.0, 0.0, -pull_z])
            phase = "hold"
        else:
            target = pose_open.copy()
            d_world = -app_dist * app_dir + shift_yz
            phase = "retreat"

    if mode == "pick" and t >= 1.55:
        u_hk = smooth((t - 1.55) / 0.45)
        target[8] = min(h.action_upper[8], target[8] + mid_hook * u_hk)
        target[9] = min(h.action_upper[9], target[9] + tip_hook * u_hk)
        target[26] = min(h.action_upper[26], target[26] + th_hook * u_hk)
    target[0:3] = R_MOUNT.T @ d_world
    target = np.clip(target, h.action_lower, h.action_upper)
    h.set_targets(target)
    h.advance(0.01, dt=0.00005 if t >= 1.10 else 0.000125)

    q = h.state.joint_q.numpy()
    pq = h.state.particle_q.numpy()
    pv = h.state.particle_qd.numpy()
    bq = h.state.body_q.numpy()
    st = h.stem_state.numpy()
    attached = bool(st[0] > 0.5)
    stem_demand = float(st[2])
    stem_peak = float(st[4])
    if (not attached) and break_t is None:
        break_t = float(h.time)
        break_demand = stem_peak

    finite = bool(all(np.isfinite(x).all() for x in (q, pq, pv, bq)))
    soft_v = float(np.nanmax(np.linalg.norm(pv, axis=1)))

    thumb_N = 0.0
    index_N = 0.0
    other_N = 0.0
    ext_contacts = 0

    c_rig = h.rigid_observation
    nr = int(c_rig.rigid_contact_count.numpy()[0])
    s0 = c_rig.rigid_contact_shape0.numpy()[:nr]
    s1 = c_rig.rigid_contact_shape1.numpy()[:nr]
    ff = c_rig.force.numpy()[:nr, :3]
    nm = c_rig.rigid_contact_normal.numpy()[:nr]
    for j in range(nr):
        b0, b1 = int(sb[s0[j]]), int(sb[s1[j]])
        if h.fruit_body not in (b0, b1):
            continue
        fn = abs(float(np.dot(ff[j], nm[j])))
        if fn <= 1e-6:
            continue
        other = b1 if b0 == h.fruit_body else b0
        if 0 <= other < h.hand_body_count:
            bname = h.body_names[other]
            if bname == "link_1_2":
                thumb_N += fn
            elif bname == "link_2_3":
                index_N += fn
            else:
                other_N += fn
            contacts_log.append([h.time, "rigid", bname, fn])
        else:
            ext_contacts += 1

    c_soft = h.contacts
    ns = int(c_soft.soft_contact_count.numpy()[0])
    sh = c_soft.soft_contact_shape.numpy()[:ns]
    ii = c_soft.soft_contact_indices.numpy()[:ns]
    bb = c_soft.soft_contact_barycentric.numpy()[:ns]
    sff = h.out_f.numpy()[:ns]
    snm = c_soft.soft_contact_normal.numpy()[:ns]
    for j in range(ns):
        if int(sb[sh[j]]) != h.fruit_body:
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
                thumb_N += fp
            elif reg == "index_distal":
                index_N += fp
            else:
                other_N += fp
            contacts_log.append([h.time, "soft", reg, fp])

    bp = bq[i_palm]
    fp_pos = bq[h.fruit_body, :3]
    rel = R.from_quat(bp[3:]).inv().apply(fp_pos - bp[:3]) if finite else np.zeros(3)
    rows.append([h.time, phase, stem_demand, int(attached), thumb_N, index_N, other_N, ext_contacts, *rel, *fp_pos, finite, soft_v])
    body_traj.append(bq)
    particle_traj.append(pq[:h.real_count])

    if step_i % 20 == 0 or step_i == n_steps - 1:
        print(
            f"[{tag}] t={h.time:.2f}s {phase:9s} att={int(attached)} stem={stem_demand:.3f}N(pk={stem_peak:.3f}) "
            f"th={thumb_N:.2f}N ix={index_N:.2f}N oth={other_N:.2f}N ext={ext_contacts} z={fp_pos[2]*1000:.1f}mm softv={soft_v:.3f}",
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
    attached=np.array([r[3] for r in rows]),
    stem_N=np.array([r[2] for r in rows]),
    thumb_N=np.array([r[4] for r in rows]),
    index_N=np.array([r[5] for r in rows]),
)
with (OUT_DIR / f"{tag}_trace.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "phase", "stem_demand_N", "attached", "thumb_tip_N", "index_tip_N", "other_N", "external_contacts", "rel_x", "rel_y", "rel_z", "x", "y", "z", "finite", "max_soft_speed_m_s"])
    w.writerows(rows)
with (OUT_DIR / f"{tag}_contacts.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "type", "body_or_region", "normal_N"])
    w.writerows(contacts_log)

times_arr = np.array([r[0] for r in rows])
rel_arr = np.array([[r[8], r[9], r[10]] for r in rows])
th_arr = np.array([r[4] for r in rows])
ix_arr = np.array([r[5] for r in rows])
ext_arr = np.array([r[7] for r in rows])
sel = times_arr >= times_arr[-1] - 0.51
slip_mm = float(np.linalg.norm(rel_arr[sel] - rel_arr[sel][0], axis=1).max() * 1000.0) if len(rel_arr[sel]) else float("nan")
summary = {
    "mode": mode,
    "tag": tag,
    "stop": stop_reason,
    "time_s": float(h.time),
    "finite": bool(all(r[14] for r in rows)),
    "attached_end": bool(rows[-1][3]),
    "break_time_s": break_t,
    "break_demand_N": break_demand,
    "peak_stem_demand_N": float(h.stem_state.numpy()[4]),
    "max_thumb_N": float(th_arr.max()),
    "max_index_N": float(ix_arr.max()),
    "hold_min_thumb_N": float(th_arr[sel].min()),
    "hold_min_index_N": float(ix_arr[sel].min()),
    "hold_max_ext": int(ext_arr[sel].max()),
    "hold_slip_mm": slip_mm,
}
(OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
print("SUMMARY:", json.dumps(summary), flush=True)

"""Run AX50 RigidTactile Scene 19 (Thin Card Sorting) with flat overhead index-pad friction slide."""
import json
import os
import time
from pathlib import Path
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation as R
from card_runtime import (
    OUT_DIR, CX, CY, TABLE_Z, CARD_TH, CARD_GAP, CARD_COUNT,
    create_card_hand, card_poses, card_contacts, evaluate_card19,
)
import newton

t0_wall = time.perf_counter()
tag = os.environ.get('TAG', 'slide_v8')
mu_card = float(os.environ.get('MU_CARD', '0.23'))
fn_target = float(os.environ.get('FN', '0.055'))
dx_slide = float(os.environ.get('DX', '0.050'))
t_slide = float(os.environ.get('TSLIDE', '1.6'))
x_start_off = float(os.environ.get('X0_OFF', '-0.010'))
y_start_off = float(os.environ.get('Y0_OFF', '0.000'))
z_app = float(os.environ.get('Z_APP', '0.020'))
kz_adm = float(os.environ.get('KZ', '0.000012'))

RIGID_ASSETS = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file()) / 'assets/rigid_pebble_1130'
cand = json.loads((RIGID_ASSETS / 'candidate.json').read_text())
anti = json.loads((RIGID_ASSETS / 'antipodal_com0_left.json').read_text())
lp_ix = np.array(anti['pad_local'][1], dtype=float)
ln_ix = np.array(anti['pad_normal_local'][1], dtype=float)
ln_ix /= np.linalg.norm(ln_ix)


def build_finger_q(h):
    q_act = np.zeros(len(h.action_names), dtype=float)
    # Index gently flexed so its broad rounded distal pad presses flat onto card5
    q_act[6:10] = [0.0, 0.75, 0.75, 0.45]
    # Middle, ring, pinky lifted straight/slightly extended so they stay well above card5
    for base in (10, 14, 18):
        q_act[base:base + 4] = [0.0, 0.0, 0.0, 0.0]
    # Thumb abducted & lifted out of the way
    q_act[22:27] = [0.40, 0.0, 0.0, 0.0, 0.0]
    return np.clip(q_act, h.action_lower + 1e-4, h.action_upper - 1e-4)


def get_link_mesh_verts_local(h, link_substr='link_2_3'):
    mm = h.rigid.mj_model
    verts = []
    for gi in range(mm.ngeom):
        gname = mm.geom(gi).name
        if link_substr in gname and mm.geom_dataid[gi] >= 0:
            mid = int(mm.geom_dataid[gi])
            vadr = int(mm.mesh_vertadr[mid])
            vnum = int(mm.mesh_vertnum[mid])
            v = np.asarray(mm.mesh_vert[vadr:vadr + vnum], dtype=float)
            gpos = np.asarray(mm.geom_pos[gi], dtype=float)
            gquat = np.asarray(mm.geom_quat[gi], dtype=float)  # wxyz
            grot = R.from_quat([gquat[1], gquat[2], gquat[3], gquat[0]])
            verts.append(grot.apply(v) + gpos)
    return np.vstack(verts)


def compute_mount():
    base_pos = np.array(cand['position'], dtype=float) + np.array([0.0, 0.0, 0.15])
    base_quat = np.array(cand['orientation'], dtype=float)
    tmp = create_card_hand(position=base_pos.tolist(), orientation=base_quat.tolist(), device=('cpu' if os.environ.get('USE_CPU', '1') == '1' else 'cuda:0'), mu_card=mu_card, tag=f'{tag}_tmp')
    q_act = build_finger_q(tmp)
    q = tmp.state.joint_q.numpy().copy()
    q[tmp.action_indices] = q_act * tmp.signs
    qd = np.zeros_like(tmp.state.joint_qd.numpy())
    wp.copy(tmp.state.joint_q, wp.array(q, dtype=wp.float32, device=tmp.model.device))
    wp.copy(tmp.state.joint_qd, wp.array(qd, dtype=wp.float32, device=tmp.model.device))
    newton.eval_fk(tmp.model, tmp.state.joint_q, tmp.state.joint_qd, tmp.state)

    bq = tmp.state.body_q.numpy()
    i_ix = tmp.body_names.index('link_2_3')
    i_palm = tmp.body_names.index('link_0_0')
    r_ix0 = R.from_quat(bq[i_ix, 3:])
    p_ix0 = bq[i_ix, :3] + r_ix0.apply(lp_ix)
    n_ix0 = r_ix0.apply(ln_ix)
    n_ix0 /= np.linalg.norm(n_ix0)
    verts_ix_local = get_link_mesh_verts_local(tmp, 'link_2_3')
    verts_ix_w0 = bq[i_ix, :3] + r_ix0.apply(verts_ix_local)

    # Align outward fingerpad normal n_ix0 straight down [0, 0, -1] (flat pad contact!)
    target_n = np.array([0.0, 0.0, -1.0])
    ax = np.cross(n_ix0, target_n)
    if np.linalg.norm(ax) > 1e-8:
        ax /= np.linalg.norm(ax)
        r_flat = R.from_rotvec(np.arccos(np.clip(np.dot(n_ix0, target_n), -1.0, 1.0)) * ax)
    else:
        r_flat = R.identity()

    # Check if palm is above (+Z) or below (-Z); flip if ln_ix was inward
    if r_flat.apply(bq[i_palm, :3] - p_ix0)[2] < 0:
        target_n = np.array([0.0, 0.0, 1.0])
        ax = np.cross(n_ix0, target_n)
        ax /= np.linalg.norm(ax)
        r_flat = R.from_rotvec(np.arccos(np.clip(np.dot(n_ix0, target_n), -1.0, 1.0)) * ax)

    # Search yaw (and small roll/pitch <= 12 deg) so palm is on +Y side (zero camera occlusion)
    # and all other fingers are well above card5!
    best = None
    other_links = [('th', 'link_1_2'), ('md', 'link_3_3'), ('rg', 'link_4_3'), ('pk', 'link_5_3')]
    other_verts_w0 = {}
    for k_l, b_l in other_links:
        bi = tmp.body_names.index(b_l)
        vl = get_link_mesh_verts_local(tmp, b_l)
        other_verts_w0[k_l] = bq[bi, :3] + R.from_quat(bq[bi, 3:]).apply(vl) - p_ix0

    for yaw in range(-180, 180, 10):
        for dp in (-20, -15, 0, 15, 20):
            for dr in (-20, -15, 0, 15, 20):
                rt = R.from_euler('zyx', [yaw, dp, dr], degrees=True) * r_flat
                palm_rel = rt.apply(bq[i_palm, :3] - p_ix0) * 1000.0
                if palm_rel[2] < 40.0 or palm_rel[1] < 15.0:
                    continue
                v_rel = rt.apply(verts_ix_w0 - p_ix0)
                z_lowest = float(v_rel[:, 2].min())
                tips_z = [float((rt.apply(other_verts_w0[k_l])[:, 2].min() - z_lowest) * 1000.0) for k_l, _ in other_links]
                min_other = min(tips_z)
                score = min_other - 0.10 * abs(palm_rel[0])
                if best is None or score > best[0]:
                    best = (score, min_other, rt, yaw, dp, dr, palm_rel, v_rel, dict(zip([k for k, _ in other_links], [round(z, 1) for z in tips_z])))

    _, min_other, rt, yaw, dp, dr, palm_rel, v_rel, tips_dict = best
    # Find exact lowest contact point on index distal mesh in rotated frame!
    lowest_mask = v_rel[:, 2] <= (v_rel[:, 2].min() + 0.0003)
    contact_off = v_rel[lowest_mask].mean(axis=0)  # relative to p_ix0 in rotated world frame!
    n_w = rt.apply(n_ix0)
    print(f'Flat-pad overhead pose: yaw={yaw} dp={dp} dr={dr} | n_w={np.round(n_w, 2).tolist()} | palm_rel_mm={np.round(palm_rel, 1).tolist()} | other_tips_z_mm={tips_dict} | contact_off_mm={np.round(contact_off*1000, 2).tolist()}', flush=True)

    palm_pos0 = bq[i_palm, :3]
    palm_rot0 = R.from_quat(bq[i_palm, 3:])
    # Settled card5 top z from object_probe.json: 70.573 + 0.40 = 70.973 mm
    card5_top_z = 0.07098
    # Place exact lowest point of index fingerpad at (CX + x_start_off, CY + y_start_off, card5_top_z + 0.0012)
    touch_pt = np.array([CX + x_start_off, CY + y_start_off, card5_top_z + 0.0012])
    target_mount = touch_pt - contact_off + rt.apply(palm_pos0 - p_ix0)
    rot_mount = rt * palm_rot0
    return target_mount, rot_mount, q_act, touch_pt, verts_ix_local


target_mount, rot_mount, q_finger, touch_pt, verts_ix_local = compute_mount()
MOUNT_POS = target_mount + np.array([0.0, 0.0, z_app])
QUAT = rot_mount.as_quat().tolist()
R_MOUNT = rot_mount.as_matrix()

h = create_card_hand(position=MOUNT_POS.tolist(), orientation=QUAT, device=('cpu' if os.environ.get('USE_CPU', '1') == '1' else 'cuda:0'), mu_card=mu_card, tag=tag)

# Initialize finger posture and firm index caps
q0 = h.state.joint_q.numpy().copy()
q0[h.action_indices] = q_finger * h.signs
qd0 = np.zeros_like(h.state.joint_qd.numpy())
wp.copy(h.state.joint_q, wp.array(q0, dtype=wp.float32, device=h.model.device))
wp.copy(h.state.joint_qd, wp.array(qd0, dtype=wp.float32, device=h.model.device))
newton.eval_fk(h.model, h.state.joint_q, h.state.joint_qd, h.state)

# Torque-limited compliant index flexion (physically caps fingertip normal force to ~0.08-0.12 N -> zero impact spikes!)
caps = h.caps.numpy().copy()
caps[h.action_indices[6]] = 0.40   # firm abduction along X
caps[h.action_indices[7]] = 0.80  # gentle MCP flexion
caps[h.action_indices[8]] = 0.80  # gentle PIP flexion
caps[h.action_indices[9]] = 0.80  # gentle DIP flexion
h.caps.assign(caps)


def sm(v):
    u = float(np.clip(v, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def set_wrist_world_delta(act, d_world):
    act[0:3] = R_MOUNT.T @ d_world
    act[3:6] = 0.0


init_poses = card_poses(h)
dt_ctrl = 1.0 / 240.0
substeps = 12
dt_sub = dt_ctrl / substeps

t_settle = 0.25
t_approach = 0.65
t_engage = 1.60
t_slide_end = t_engage + t_slide
t_lift_end = t_slide_end + 0.35
t_total = 4.00

steps = int(round(t_total / dt_ctrl))
times, poses_seq, top_c_seq, other_c_seq, edge_c_seq = [], [], [], [], []
top_f_seq, top_fx_seq, layer_loads_seq, q_traj = [], [], [], []

i_ix = h.body_names.index('link_2_3')
d_approach = None
zs = 0.0
zs_touch = None
t_touch = None
top_f_filt = 0.0

for k in range(steps):
    if d_approach is None and k * dt_ctrl >= t_settle:
        bq = h.state.body_q.numpy()
        r_ix_live = R.from_quat(bq[i_ix, 3:])
        v_live = bq[i_ix, :3] + r_ix_live.apply(verts_ix_local)
        low_mask = v_live[:, 2] <= (v_live[:, 2].min() + 0.0003)
        pt_live = v_live[low_mask].mean(axis=0)
        c5_pos = card_poses(h)[4, :3]
        des_pt = np.array([c5_pos[0] + x_start_off, c5_pos[1] + y_start_off, c5_pos[2] + 0.0004 - 0.0030])
        d_approach = des_pt - pt_live
        print(f'Live settled contact pt at t={k*dt_ctrl:.2f}s: pt={np.round(pt_live*1000,2).tolist()}mm -> des={np.round(des_pt*1000,2).tolist()}mm, d_app={np.round(d_approach*1000,2).tolist()}mm', flush=True)

    for sub in range(substeps):
        t = k * dt_ctrl + sub * dt_sub
        if t < t_settle or d_approach is None:
            dw = np.zeros(3, dtype=float)
        else:
            dw = d_approach * sm((t - t_settle) / (t_approach - t_settle))

        t_eng_live = (t_touch + 0.35) if t_touch is not None else 99.0
        t_end_live = t_eng_live + t_slide
        t_lift_live = t_end_live + 0.35

        if t > t_approach and t < t_end_live + 0.05:
            if zs_touch is None:
                dz_step = -8.0e-7  # ~2.3 mm/s smooth vertical-only touchdown at 3840 Hz
                zs = float(np.clip(zs + dz_step, -0.010, 0.010))
            else:
                dz_step = float(np.clip(kz_adm * (top_f_filt - fn_target), -4.0e-7, 2.5e-6))
                zs = float(np.clip(zs + dz_step, zs_touch - 0.00005, zs_touch + 0.004))

        dw[2] += zs
        if t > t_eng_live:
            dw[0] += dx_slide * sm((t - t_eng_live) / t_slide)
        if t > t_end_live:
            dw[2] += 0.025 * sm((t - t_end_live) / (t_lift_live - t_end_live))

        act = q_finger.copy()
        set_wrist_world_delta(act, dw)
        h.set_targets(np.clip(act, h.action_lower + 1e-5, h.action_upper - 1e-5))
        h.step(dt=dt_sub)
        cc_sub = card_contacts(h)
        if zs_touch is None and cc_sub['top_force_N'] > 0.005:
            zs_touch = zs
            t_touch = t
            print(f'First gentle contact on card5 at t={t:.3f}s, f={cc_sub["top_force_N"]:.4f}N, zs_touch={zs_touch*1000:.2f}mm', flush=True)
        top_f_filt = 0.95 * top_f_filt + 0.05 * cc_sub['top_force_N']

    t_now = (k + 1) * dt_ctrl
    p_now = card_poses(h)
    cc = card_contacts(h)

    times.append(t_now)
    poses_seq.append(p_now)
    top_c_seq.append(cc['top_contacts'])
    other_c_seq.append(cc['other_contacts'])
    edge_c_seq.append(cc['edge_contacts'])
    top_f_seq.append(cc['top_force_N'])
    top_fx_seq.append(cc['top_fx_N'])
    layer_loads_seq.append(cc['layer_loads_N'])
    if k % 4 == 0:
        q_traj.append(h.state.joint_q.numpy().copy())

res = evaluate_card19(times, poses_seq, init_poses, top_c_seq, other_c_seq, edge_c_seq)
res['tag'] = tag
res['mu_card'] = mu_card
res['wall_s'] = round(time.perf_counter() - t0_wall, 2)
res['max_top_force_N'] = float(np.max(top_f_seq))
res['median_slide_force_N'] = float(np.median([f for t_i, f in zip(times, top_f_seq) if (t_touch + 0.35 if t_touch else 99.0) <= t_i <= ((t_touch + 0.35 + t_slide) if t_touch else 99.0) and f > 1e-4] or [0.0]))
res['slide_contact_frac'] = float(np.mean([c > 0 for t_i, c in zip(times, top_c_seq) if (t_touch + 0.35 if t_touch else 99.0) <= t_i <= ((t_touch + 0.35 + t_slide) if t_touch else 99.0)]))
res['live_mu_info'] = h.live_mu_info
res['params'] = {
    'fn_target': fn_target, 'dx_slide': dx_slide, 't_slide': t_slide,
    'x_start_off': x_start_off, 'y_start_off': y_start_off, 'kz_adm': kz_adm,
}

(OUT_DIR / f'{tag}_metrics.json').write_text(json.dumps(res, indent=2))
np.savez_compressed(
    OUT_DIR / f'{tag}_traj.npz',
    times=np.asarray(times, dtype=np.float32),
    poses=np.asarray(poses_seq, dtype=np.float32),
    init_poses=np.asarray(init_poses, dtype=np.float32),
    top_f=np.asarray(top_f_seq, dtype=np.float32),
    top_fx=np.asarray(top_fx_seq, dtype=np.float32),
    top_c=np.asarray(top_c_seq, dtype=np.int32),
    other_c=np.asarray(other_c_seq, dtype=np.int32),
    edge_c=np.asarray(edge_c_seq, dtype=np.int32),
    layer_loads=np.asarray(layer_loads_seq, dtype=np.float32),
    q_traj=np.asarray(q_traj, dtype=np.float32),
    mount_pos=MOUNT_POS,
    mount_quat=np.asarray(QUAT, dtype=np.float64),
)
print(json.dumps(res, indent=2), flush=True)

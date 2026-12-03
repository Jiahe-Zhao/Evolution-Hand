"""Scene 09 AX50 full continuous trial: approach, thumb/index pinch, lift,
transfer, place on base stone, release, retreat, observe. Only hand/wrist joint
targets are commanded. Records 200 Hz state + contacts (sample at end of each
5 ms block; 40 physics substeps of 0.125 ms)."""
import csv, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from stack_runtime import *  # noqa
from scipy.spatial.transform import Rotation as R

TAG = os.environ.get('TAG', 'trial_v1')
plan = json.loads((OUT / os.environ.get('PLAN', 'plan.json')).read_text())
CAP = float(os.environ.get('CAP', '.12'))
RELEASE_GAP = float(os.environ.get('RELEASE_GAP', '.0015'))  # m above base support at release
LIFT = float(os.environ.get('LIFT', '.04'))
T_END = float(os.environ.get('T_END', '7.0'))
DT = .000125; BLK = .005
UP_START = .04  # hand starts 40 mm above the grasp pose

mount = np.array(plan['position']) + [0, 0, UP_START]; quat = plan['orientation']; Rm = R.from_quat(quat).as_matrix()
h = StackRuntime(side='left', wrist='six_axis', position=mount.tolist(), orientation=quat, gravity=(0, 0, -9.81))
A = h.action_names; n = len(A)


def pose(key):
    t = np.zeros(n)
    for k, v in plan[key].items(): t[A.index(k)] = v
    for f in (3, 4, 5):  # keep other fingers curled out of the way
        t[A.index(f'digit_{f}_flex_1')] = 1.0; t[A.index(f'digit_{f}_flex_2')] = 1.2; t[A.index(f'digit_{f}_flex_3')] = 1.0
    return t


P_open, P_close = pose('open'), pose('close')
caps = h.caps.numpy()
for k in plan['close']: caps[h.action_indices[A.index(k)]] = CAP
h.caps.assign(caps)
sm = lambda u: np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1))
sb = h.model.shape_body.numpy(); labels = [short(s) for s in h.model.shape_label]
HB = h.hand_body_count; U, L = h.upper, h.lower
dxy = LOW0[:2] - UP0[:2]
# base support top (lower center + 10 mm table ring) and upper sole (-4 mm)
z_place = None

rows, crow, bodies, parts, jq, tg = [], [], [], [], [], []
state = dict(phase='preshape', t_phase=0., lift_z=None, dz=-UP_START, xy=np.zeros(2), grip=0.)
t0 = time.time(); stop = 'completed'; t = 0.
d_world = np.array([0, 0, 0.]); g = 0.
while t < T_END - 1e-9:
    ph = state['phase']
    bq = h.state.body_q.numpy(); up, lo_ = bq[U], bq[L]
    # ---------------- scripted phase machine (timing + measured stone pose only) -----------
    if t < .4: ph = 'preshape'; g = 0.; tgt = P_open * sm(t / .4); d_world = np.r_[0, 0, 0.]
    elif t < 1.0: ph = 'descend'; tgt = P_open; d_world = np.r_[0, 0, -UP_START * sm((t - .4) / .6)]
    elif t < 1.15: ph = 'settle'; tgt = P_open; d_world = np.r_[0, 0, -UP_START]
    elif t < 1.85: ph = 'close'; g = sm((t - 1.15) / .7); tgt = P_open + (P_close - P_open) * g; d_world = np.r_[0, 0, -UP_START]
    elif t < 2.05: ph = 'hold'; tgt = P_close; d_world = np.r_[0, 0, -UP_START]
    elif t < 2.85: ph = 'lift'; tgt = P_close; d_world = np.r_[0, 0, -UP_START + LIFT * sm((t - 2.05) / .8)]
    elif t < 3.65: ph = 'transfer'; tgt = P_close; d_world = np.r_[dxy * sm((t - 2.85) / .8), -UP_START + LIFT]
    elif t < 4.45:
        ph = 'lower'; tgt = P_close
        if z_place is None:
            # target: upper sole RELEASE_GAP above base table, using measured stone heights
            base_top = lo_[2] + .0100 + .0004; sole = up[2] - .0040
            z_place = (-UP_START + LIFT) - (sole - base_top - RELEASE_GAP); state['z_lift_hold'] = -UP_START + LIFT
            print('PLACE plan dz', z_place, 'sole', sole, 'top', base_top, flush=True)
        d_world = np.r_[dxy, state['z_lift_hold'] + (z_place - state['z_lift_hold']) * sm((t - 3.65) / .8)]
    elif t < 4.65: ph = 'pre_release'; tgt = P_close; d_world = np.r_[dxy, z_place]
    elif t < 5.15: ph = 'release'; u = sm((t - 4.65) / .5); tgt = P_close + (P_open - P_close) * u; d_world = np.r_[dxy, z_place]
    elif t < 5.75: ph = 'retreat'; tgt = P_open; d_world = np.r_[dxy, z_place + .03 * sm((t - 5.15) / .6)]
    else: ph = 'observe'; tgt = P_open; d_world = np.r_[dxy, z_place + .03]
    tgt = tgt.copy(); tgt[0:3] = Rm.T @ d_world
    tgt = np.clip(tgt, h.action_lower, h.action_upper)
    h.set_targets(tgt); h.advance(BLK, dt=DT); t = round(t + BLK, 6)
    # ---------------- measurement -----------------
    q = h.state.joint_q.numpy(); bq = h.state.body_q.numpy(); pq = h.state.particle_q.numpy(); pv = h.state.particle_qd.numpy()
    finite = bool(all(np.isfinite(x).all() for x in (q, bq, pq, pv)))
    up, lo_ = bq[U].astype(float), bq[L].astype(float)
    thumb = index = other = hand_lower = up_low = up_env = 0.
    ob = h.rigid_observation; nr = int(ob.rigid_contact_count.numpy()[0])
    s0 = ob.rigid_contact_shape0.numpy()[:nr]; s1 = ob.rigid_contact_shape1.numpy()[:nr]; ff = ob.force.numpy()[:nr, :3]; nm = ob.rigid_contact_normal.numpy()[:nr]
    for a, b, f, nn in zip(s0, s1, ff, nm):
        ba, bb = int(sb[a]), int(sb[b]); fn = abs(float(f @ nn))
        if fn <= 1e-7 or not ({ba, bb} & {U, L}): continue
        oth = bb if ba in (U, L) else ba; me = ba if ba in (U, L) else bb
        if {ba, bb} == {U, L}: up_low += fn; continue
        if 0 <= oth < HB:
            nmh = h.body_names[oth]
            if me == U:
                if nmh == 'link_1_2': thumb += fn
                elif nmh == 'link_2_3': index += fn
                else: other += fn
            else: hand_lower += fn
            crow.append([t, 'rigid', nmh, 'upper' if me == U else 'lower', fn])
        elif oth < 0 and me == U: up_env += fn
    c = h.contacts; ns = int(c.soft_contact_count.numpy()[0]); sh = c.soft_contact_shape.numpy()[:ns]
    ii = c.soft_contact_indices.numpy()[:ns]; bc = c.soft_contact_barycentric.numpy()[:ns]; sf = h.out_f.numpy()[:ns]; sn = c.soft_contact_normal.numpy()[:ns]
    for j in range(ns):
        me = int(sb[sh[j]])
        if me not in (U, L): continue
        fn = abs(float(sf[j] @ sn[j]))
        if fn <= 1e-7: continue
        w = {}
        for pid, ww in zip(ii[j], bc[j]):
            if ww > 0 and 0 <= pid < h.real_count:
                r_ = h.region_names[h.regions[pid]] if h.regions[pid] >= 0 else 'other'; w[r_] = w.get(r_, 0.) + float(ww)
        for r_, ww in w.items():
            if me == L: hand_lower += fn * ww
            elif r_ == 'index_distal': index += fn * ww
            else: other += fn * ww
            crow.append([t, 'soft', r_, 'upper' if me == U else 'lower', fn * ww])
    rel = R.from_quat(lo_[3:]).inv(); pos = rel.apply(up[:3] - lo_[:3]); rot = rel * R.from_quat(up[3:])
    tilt = float(np.rad2deg(np.arccos(np.clip(rot.as_matrix()[2, 2], -1, 1))))
    touch = (thumb + index + other + hand_lower) > 0
    rows.append(dict(time_s=t, phase=ph, ux=up[0], uy=up[1], uz=up[2], uqx=up[3], uqy=up[4], uqz=up[5], uqw=up[6],
                     lx=lo_[0], ly=lo_[1], lz=lo_[2], lqx=lo_[3], lqy=lo_[4], lqz=lo_[5], lqw=lo_[6],
                     thumb_N=thumb, index_N=index, other_hand_upper_N=other, hand_lower_N=hand_lower,
                     upper_lower_N=up_low, upper_env_N=up_env, rel_x_mm=pos[0] * 1e3, rel_y_mm=pos[1] * 1e3, rel_z_mm=pos[2] * 1e3,
                     tilt_deg=tilt, lower_disp_mm=float(np.linalg.norm(lo_[:3] - LOW0) * 1e3), hand_touch=int(touch), finite=int(finite),
                     soft_v=float(np.nanmax(np.linalg.norm(pv, axis=1))), grip=g))
    bodies.append(bq.copy()); jq.append(q[:h.hand_dof_count].copy()); tg.append(tgt)
    if len(rows) % 2 == 0: parts.append(pq[:h.real_count].astype(np.float32))
    if len(rows) % 20 == 0:
        print(f'[{TAG}] t={t:.2f} {ph:11s} up=({up[0]*1e3:.1f},{up[1]*1e3:.1f},{up[2]*1e3:.1f}) th={thumb:.3f} ix={index:.3f} oth={other:.3f} '
              f'hl={hand_lower:.3f} ul={up_low:.3f} env={up_env:.3f} rel_z={pos[2]*1e3:.2f} tilt={tilt:.2f} low={rows[-1]["lower_disp_mm"]:.2f} wall={time.time()-t0:.0f}', flush=True)
    if not finite or rows[-1]['soft_v'] > 25: stop = 'nonfinite_or_runaway'; break

OUTD = OUT
np.savez_compressed(OUTD / f'{TAG}.npz', time=np.array([r['time_s'] for r in rows]), body_q=np.array(bodies), body_names=np.array(h.body_names_all),
                    particles=np.array(parts), particle_every=2, tri=h.model.tri_indices.numpy(), joint_q=np.array(jq), targets=np.array(tg),
                    upper=U, lower=L, hand_body_count=HB)
with (OUTD / f'{TAG}_trace.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with (OUTD / f'{TAG}_contacts.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['time_s', 'type', 'hand_part', 'stone', 'normal_N']); w.writerows(crow)
(OUTD / f'{TAG}_run.json').write_text(json.dumps(dict(tag=TAG, stop=stop, sim_time_s=t, wall_s=time.time() - t0, cap_Nm=CAP, release_gap_m=RELEASE_GAP,
    lift_m=LIFT, dt=DT, sample_s=BLK, plan=plan, z_place=z_place, mount=mount.tolist()), indent=1))
print('DONE', stop, flush=True)

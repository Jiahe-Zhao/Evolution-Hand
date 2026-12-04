"""AX50 RigidTactile RL Environment for Scene 16 (Latch Unlock + Lid Open).

Physical acceptance is audited at every physics substep (penetration, self
contact, finite state, pre-unlock lid angle) and shared with training and the
standalone evaluator via ``latch16_logic``.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from portable_runtime import bootstrap  # noqa: E402
bootstrap()
import newton  # noqa: E402
import warp as wp  # noqa: E402
from ax50_rigid.scenes import create  # noqa: E402

from latch16_logic import (  # noqa: E402
    HOLD_STEPS,
    LID_OPEN_DEG,
    PENETRATION_LIMIT_MM,
    PHYSICAL_FAIL_PENALTY,
    SELF_CONTACT_LIMIT_N,
    SUCCESS_BONUS,
    UNLOCK_MM,
    evaluate_acceptance,
    latch16_reward,
)

R_MOUNT = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=float)
INIT_TIP = np.array([-0.128, 0.001, 0.130], dtype=float)
BASE_MOUNT = INIT_TIP - np.array([-0.1111, -0.0277, 0.0], dtype=float)

# Key bodies for compact 3D tactile representation (5 distal tips + index mid/prox + palm)
TACTILE_BODIES = [
    'link_0_0',
    'link_1_2',
    'link_2_1', 'link_2_2', 'link_2_3',
    'link_3_3', 'link_4_3', 'link_5_3',
]
TIP_BODIES = ['link_1_2', 'link_2_3', 'link_3_3', 'link_4_3', 'link_5_3']

BOLT_APPROACH = np.array([-0.167, 0.020, 0.094])
LID_APPROACH = np.array([-0.153, -0.002, 0.092])
RAD2DEG = 57.29577951308232

# Audit accumulators: [max penetration mm, max self-contact N, max hand-contact N,
# pre-unlock max lid deg, last bolt mm]
_AUDIT_PEN, _AUDIT_SELF, _AUDIT_HAND, _AUDIT_PRELID, _AUDIT_BOLT = range(5)


@wp.kernel
def _audit_latch_kernel(
    joint_q: wp.array(dtype=float),
    bolt_q: int,
    lid_q: int,
    shape_body: wp.array(dtype=int),
    contact_count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    force: wp.array(dtype=wp.spatial_vector),
    dist: wp.array(dtype=float),
    n_hand: int,
    dt: float,
    stats: wp.array(dtype=float),
    flags: wp.array(dtype=int),
):
    tid = wp.tid()
    if tid == 0:
        bolt_mm = joint_q[bolt_q] * 1000.0
        lid_deg = joint_q[lid_q] * 57.29577951308232
        stats[4] = bolt_mm
        if flags[0] == 0:
            # Include the crossing substep: do not hide simultaneous forced opening.
            stats[3] = wp.max(stats[3], lid_deg)
            if bolt_mm > 8.0:
                flags[0] = 1
        if flags[0] != 0 and lid_deg >= 60.0 and stats[3] < 3.0:
            stats[5] = stats[5] + dt
        else:
            stats[5] = 0.0

    n = contact_count[0]
    if tid < n:
        b0 = shape_body[shape0[tid]]
        b1 = shape_body[shape1[tid]]
        is0 = b0 >= 0 and b0 < n_hand
        is1 = b1 >= 0 and b1 < n_hand
        f = wp.spatial_top(force[tid])
        mag = wp.length(f)
        if is0 or is1:
            depth_mm = wp.max(0.0, -dist[tid]) * 1000.0
            if depth_mm > stats[0]:
                wp.atomic_max(stats, 0, depth_mm)
            if mag > stats[2]:
                wp.atomic_max(stats, 2, mag)
            if is0 and is1 and mag > stats[1]:
                wp.atomic_max(stats, 1, mag)


@wp.kernel
def _audit_finite_kernel(
    joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float),
    bad: wp.array(dtype=int),
):
    i = wp.tid()
    if not wp.isfinite(joint_q[i]):
        wp.atomic_add(bad, 0, 1)
    if not wp.isfinite(joint_qd[i]):
        wp.atomic_add(bad, 0, 1)


class Latch16TactileEnv:
    """Single-env AX50 RigidTactile Latch16 RL environment with domain randomization."""

    def __init__(
        self,
        side='left',
        device='cuda:0',
        control_dt=0.02,
        sim_dt=0.00025,
        max_steps=260,
        use_tactile=True,
        randomize=True,
        rand_xyz_m=0.015,
        rand_rot_rad=0.04,
        rand_finger_rad=0.05,
        rand_mu_range=(0.65, 1.05),
        seed=0,
    ):
        self.side = side
        self.device = device
        self.control_dt = float(control_dt)
        self.sim_dt = float(sim_dt)
        self.max_steps = int(max_steps)
        self.use_tactile = bool(use_tactile)
        self.randomize = bool(randomize)
        self.rand_xyz_m = float(rand_xyz_m)
        self.rand_rot_rad = float(rand_rot_rad)
        self.rand_finger_rad = float(rand_finger_rad)
        self.rand_mu_range = tuple(rand_mu_range)
        self.rng = np.random.default_rng(seed)

        quat = R.from_matrix(R_MOUNT).as_quat()
        h = create('16', side=side, wrist='six_axis', position=BASE_MOUNT, orientation=quat, iterations=50, device=device)
        idx_tip = h.body_names.index('link_2_3')
        correction = INIT_TIP - h.state.body_q.numpy()[idx_tip, :3]
        if np.linalg.norm(correction) > 1e-5:
            h = create('16', side=side, wrist='six_axis', position=BASE_MOUNT + correction, orientation=quat, iterations=50, device=device)

        self.h = h
        self.n_dof = len(h.action_names)
        self.idx_tip = idx_tip
        self.init_tip_actual = h.state.body_q.numpy()[idx_tip, :3].copy()

        # Wrist world-frame Jacobian B (3x3): d_world = B @ d_wrist_q
        q0 = h.state.joint_q.numpy().copy()
        tmp = h.model.state()
        B = []
        for k in range(3):
            q = q0.copy()
            q[h.action_indices[k]] += 0.001 * h.signs[k]
            tmp.joint_q.assign(q)
            newton.eval_fk(h.model, tmp.joint_q, tmp.joint_qd, tmp)
            B.append((tmp.body_q.numpy()[idx_tip, :3] - self.init_tip_actual) / 0.001)
        self.B = np.array(B, dtype=float).T
        self.B_inv = np.linalg.inv(self.B)

        self.tip_body_ids = [h.body_names.index(b) for b in TIP_BODIES]
        self.tactile_body_ids = [h.body_names.index(b) for b in TACTILE_BODIES]

        # Delta-target action scaling (at 50 Hz)
        self.act_scale = np.full(self.n_dof, 0.35, dtype=np.float32)
        self.act_scale[0:3] = 0.025   # smooth closed-loop PD offset relative to live q_act
        self.act_scale[3:6] = 0.04    # wrist rotation
        self.lo = h.action_lower.astype(np.float32)
        self.hi = h.action_upper.astype(np.float32)

        self.obs_dim = 27 + 27 + 15 + 6 + 6 + 4 + 27 + len(TACTILE_BODIES) * 4  # 144
        self.act_dim = self.n_dof  # 27

        # Substep physical audit buffers (kept stable so the CUDA graph can cache them)
        self._n_q = int(h.state.joint_q.shape[0])
        self._audit_stats = wp.zeros(6, dtype=float, device=device)
        self._audit_flags = wp.zeros(1, dtype=int, device=device)
        self._audit_bad = wp.zeros(1, dtype=int, device=device)
        self._audit_cb = self._audit_substep

        self.cur_target = np.zeros(self.n_dof, dtype=np.float32)
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)
        self.step_count = 0
        self.unlocked_ever = False
        self.pre_unlock_max_lid = 0.0
        self.open_hold_steps = 0
        self.prev_bolt = 0.0
        self.prev_lid = 0.0
        self.prev_dist_bolt = 0.0
        self.prev_dist_lid = 0.0
        self.cur_mu = 0.80
        self.start_offset_world = np.zeros(3, dtype=float)

    # ------------------------------------------------------------------ audit
    def _audit_substep(self):
        """Launch penetration/self-contact/lid/finite audits for one physics substep."""
        c = self.h.contacts
        wp.launch(
            _audit_latch_kernel,
            dim=int(c.rigid_contact_max),
            inputs=[
                self.h.state.joint_q,
                int(self.h.slide_q),
                int(self.h.lid_q),
                self.h.model.shape_body,
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.force,
                self.h.rigid.mjw_data.contact.dist,
                int(self.h.hand_body_count),
                float(self.sim_dt),
                self._audit_stats,
                self._audit_flags,
            ],
            device=self.device,
        )
        wp.launch(
            _audit_finite_kernel,
            dim=self._n_q,
            inputs=[self.h.state.joint_q, self.h.state.joint_qd, self._audit_bad],
            device=self.device,
        )

    def _zero_audit(self):
        self._audit_stats.zero_()
        self._audit_flags.zero_()
        self._audit_bad.zero_()

    def _set_mu(self, mu_val):
        self.cur_mu = float(mu_val)
        self.h.model.shape_material_mu.assign(np.full(self.h.model.shape_count, self.cur_mu, dtype=np.float32))
        self.h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    def _get_obs_and_state(self):
        obs_dict = self.h.observe()
        q_act = np.asarray(obs_dict['joint_position'], dtype=np.float32)
        qd_act = np.asarray(obs_dict['joint_velocity'], dtype=np.float32)
        bq = self.h.state.body_q.numpy()
        q_full = self.h.state.joint_q.numpy()

        tips_w = bq[self.tip_body_ids, :3].astype(np.float32)  # (5, 3)
        ix_pos = bq[self.idx_tip, :3].astype(np.float32)
        bolt_pos = bq[self.h.bolt_body, :3].astype(np.float32)
        lid_pos = bq[self.h.lid_body, :3].astype(np.float32)

        bolt_mm = float(q_full[self.h.slide_q] * 1000.0)
        lid_rad = float(q_full[self.h.lid_q])
        lid_deg = float(np.rad2deg(lid_rad))
        unlocked = 1.0 if bolt_mm > UNLOCK_MM else 0.0

        # Tactile features (real rigid solver external forces on 8 key hand bodies)
        if self.use_tactile:
            tac_f = np.asarray(obs_dict['tactile']['external_window_mean_force_on_body_N'], dtype=np.float32)[self.tactile_body_ids]
            tac_m = np.asarray(obs_dict['tactile']['external_window_mean_sum_force_magnitudes_N'], dtype=np.float32)[self.tactile_body_ids]
            tac_feat = np.concatenate([np.tanh(tac_f / 2.0).ravel(), np.tanh(tac_m / 2.0)], axis=0)
            tac_sum = float(tac_m.sum())
        else:
            tac_feat = np.zeros(len(TACTILE_BODIES) * 4, dtype=np.float32)
            tac_sum = 0.0

        rel_bolt = (bolt_pos - ix_pos) * 10.0
        rel_lid = (lid_pos - ix_pos) * 10.0

        vec = np.concatenate([
            q_act,
            np.clip(qd_act * 0.2, -5.0, 5.0),
            (tips_w - self.init_tip_actual.astype(np.float32)).ravel() * 10.0,
            (bolt_pos - self.init_tip_actual.astype(np.float32)) * 10.0,
            (lid_pos - self.init_tip_actual.astype(np.float32)) * 10.0,
            rel_bolt,
            rel_lid,
            np.array([bolt_mm / 15.0, lid_rad / 1.4, unlocked, 1.0 if self.unlocked_ever else 0.0], dtype=np.float32),
            self.prev_act,
            tac_feat,
        ], axis=0).astype(np.float32)

        info = {
            'bolt_mm': bolt_mm,
            'lid_deg': lid_deg,
            'unlocked': bool(bolt_mm > UNLOCK_MM),
            'ix_pos': ix_pos,
            'bolt_pos': bolt_pos,
            'lid_pos': lid_pos,
            'tac_sum_N': tac_sum,
            'finite': bool(np.isfinite(q_full).all() and np.isfinite(bq).all() and np.isfinite(vec).all()),
        }
        return vec, info

    # ------------------------------------------------------------------ reset
    def reset(self, randomize=None, start_offset_world=None, mu=None, params=None):
        self.h.reset()
        use_rand = self.randomize if randomize is None else bool(randomize)
        if params is not None:
            use_rand = False

        if mu is not None:
            self._set_mu(mu)
        elif params is not None and 'mu' in params:
            self._set_mu(params['mu'])
        elif use_rand:
            self._set_mu(self.rng.uniform(self.rand_mu_range[0], self.rand_mu_range[1]))
        else:
            self._set_mu(0.80)

        target = np.zeros(self.n_dof, dtype=np.float32)
        apply_fk = False
        if params is not None:
            off = np.asarray(params.get('start_offset_world', np.zeros(3)), dtype=float)
            rot = np.asarray(params.get('rot_rad', np.zeros(3)), dtype=float)
            fing = np.asarray(params.get('finger_rad', np.zeros(self.n_dof - 6)), dtype=float)
            self.start_offset_world = off
            target[0:3] = (self.B_inv @ off).astype(np.float32)
            target[3:6] = rot.astype(np.float32)
            target[6:] = fing.astype(np.float32)
            apply_fk = True
        elif start_offset_world is not None:
            self.start_offset_world = np.asarray(start_offset_world, dtype=float)
            target[0:3] = (self.B_inv @ self.start_offset_world).astype(np.float32)
            apply_fk = True
        elif use_rand:
            self.start_offset_world = self.rng.uniform(-self.rand_xyz_m, self.rand_xyz_m, size=3)
            target[0:3] = (self.B_inv @ self.start_offset_world).astype(np.float32)
            target[3:6] = self.rng.uniform(-self.rand_rot_rad, self.rand_rot_rad, size=3).astype(np.float32)
            target[6:] = self.rng.uniform(-self.rand_finger_rad, self.rand_finger_rad, size=self.n_dof - 6).astype(np.float32)
            apply_fk = True
        else:
            self.start_offset_world = np.zeros(3, dtype=float)

        target = np.clip(target, self.lo + 1e-4, self.hi - 1e-4)

        # Apply the starting hand configuration immediately via FK + one short settle step.
        if apply_fk:
            q_full = self.h.state.joint_q.numpy().copy()
            q_full[self.h.action_indices] = target * self.h.signs
            self.h.state.joint_q.assign(q_full)
            self.h.state.joint_qd.zero_()
            newton.eval_fk(self.h.model, self.h.state.joint_q, self.h.state.joint_qd, self.h.state)

        self.cur_target = target.copy()
        self.h.set_targets(self.cur_target)
        self._zero_audit()
        self.h.advance(0.01, dt=self.sim_dt, substep_hook=self._audit_cb)
        self._zero_audit()

        self.step_count = 0
        self.unlocked_ever = False
        self.pre_unlock_max_lid = 0.0
        self.open_hold_steps = 0
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)

        obs, info = self._get_obs_and_state()
        self.prev_bolt = info['bolt_mm']
        self.prev_lid = info['lid_deg']
        self.prev_dist_bolt = float(np.linalg.norm(info['ix_pos'] - BOLT_APPROACH))
        self.prev_dist_lid = float(np.linalg.norm(info['ix_pos'] - LID_APPROACH))
        return obs

    # ------------------------------------------------------------------- step
    def step(self, action):
        act_raw = np.asarray(action, dtype=np.float32)
        act = np.clip(act_raw, -1.0, 1.0)
        q_now = np.asarray(self.h.observe()['joint_position'], dtype=np.float32)
        self.cur_target = np.clip(q_now + self.act_scale * act, self.lo + 1e-4, self.hi - 1e-4)
        self.prev_act = act.copy()
        self.h.set_targets(self.cur_target)
        self.h.advance(self.control_dt, dt=self.sim_dt, substep_hook=self._audit_cb)
        self.step_count += 1

        stats = np.array(self._audit_stats.numpy(), dtype=float, copy=True)
        flags = np.array(self._audit_flags.numpy(), dtype=int, copy=True)
        bad = int(self._audit_bad.numpy()[0])

        q_full = self.h.state.joint_q.numpy()
        bolt = float(q_full[self.h.slide_q] * 1000.0)
        lid = float(np.rad2deg(q_full[self.h.lid_q]))

        ever_before = bool(self.unlocked_ever)
        unlocked_now = bool(flags[0] != 0 or bolt > UNLOCK_MM)
        self.unlocked_ever = bool(ever_before or unlocked_now)
        self.pre_unlock_max_lid = float(stats[_AUDIT_PRELID])
        max_pen = float(stats[_AUDIT_PEN])
        max_self = float(stats[_AUDIT_SELF])
        max_hand = float(stats[_AUDIT_HAND])

        obs, info = self._get_obs_and_state()
        finite = bool(info['finite'] and bad == 0)

        d_bolt = float(np.linalg.norm(info['ix_pos'] - BOLT_APPROACH))
        d_lid = float(np.linalg.norm(info['ix_pos'] - LID_APPROACH))

        rew, unlocked_event = latch16_reward(
            act=act,
            bolt_mm=bolt,
            lid_deg=lid,
            prev_bolt_mm=self.prev_bolt,
            prev_lid_deg=self.prev_lid,
            prev_dist_bolt=self.prev_dist_bolt,
            dist_bolt=d_bolt,
            prev_dist_lid=self.prev_dist_lid,
            dist_lid=d_lid,
            unlocked_ever_before=ever_before,
            unlocked_now=unlocked_now,
        )

        # Continuous hold is measured at physics substeps, not sampled endpoints.
        self.open_hold_steps = int((float(stats[5]) + 1e-6) / self.control_dt)

        acceptance = evaluate_acceptance(
            finite=finite,
            max_penetration_mm=max_pen,
            max_self_contact_N=max_self,
            unlocked_ever=self.unlocked_ever,
            pre_unlock_max_lid_deg=self.pre_unlock_max_lid,
            hold_steps=self.open_hold_steps,
            lid_deg=lid,
        )
        success = bool(acceptance['passed'])
        physical_fail = not bool(acceptance['physical_ok'])

        if success:
            rew += SUCCESS_BONUS
        if physical_fail:
            rew = PHYSICAL_FAIL_PENALTY
        if not finite:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
        info["finite"] = finite

        timeout = bool((not success) and (not physical_fail) and self.step_count >= self.max_steps)
        terminated = bool(success or physical_fail)
        done = bool(terminated or timeout)

        self.prev_bolt = bolt
        self.prev_lid = lid
        self.prev_dist_bolt = d_bolt
        self.prev_dist_lid = d_lid
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)

        info['success'] = success
        info['task_success'] = bool(acceptance['task_success'])
        info['physical_ok'] = bool(acceptance['physical_ok'])
        info['acceptance'] = acceptance
        info['unlocked_ever'] = self.unlocked_ever
        info['unlocked_event'] = bool(unlocked_event)
        info['pre_unlock_max_lid'] = self.pre_unlock_max_lid
        info['hold_steps'] = int(self.open_hold_steps)
        info['hold_duration_s'] = float(stats[5])
        info['max_penetration_mm'] = max_pen
        info['max_self_contact_N'] = max_self
        info['max_hand_contact_N'] = max_hand
        info['penetration_limit_mm'] = PENETRATION_LIMIT_MM
        info['self_contact_limit_N'] = SELF_CONTACT_LIMIT_N
        info['act_clip_frac'] = float(np.mean(np.abs(act_raw) > 1.0))
        info['step'] = self.step_count
        info['terminated'] = terminated
        info['truncated'] = timeout
        info['timeout'] = timeout
        return obs, float(rew), done, info

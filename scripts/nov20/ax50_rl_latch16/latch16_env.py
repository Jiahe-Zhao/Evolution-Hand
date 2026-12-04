"""AX50 RigidTactile RL Environment for Scene 16 (Latch Unlock + Lid Open)."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

RIGID_REPO = Path('/home/zjh/evolution_rigid_tactile_20261130')
if str(RIGID_REPO) not in sys.path:
    sys.path.insert(0, str(RIGID_REPO))

from portable_runtime import bootstrap  # noqa: E402
bootstrap()
import newton  # noqa: E402
from ax50_rigid.scenes import create  # noqa: E402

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

        self.cur_target = np.zeros(self.n_dof, dtype=np.float32)
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)
        self.step_count = 0
        self.unlocked_ever = False
        self.pre_unlock_max_lid = 0.0
        self.open_hold_steps = 0
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)
        self.prev_bolt = 0.0
        self.prev_lid = 0.0
        self.prev_dist_bolt = 0.0
        self.prev_dist_lid = 0.0
        self.cur_mu = 0.80
        self.start_offset_world = np.zeros(3, dtype=float)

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
        unlocked = 1.0 if bolt_mm > 8.0 else 0.0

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
            'unlocked': bool(bolt_mm > 8.0),
            'ix_pos': ix_pos,
            'bolt_pos': bolt_pos,
            'lid_pos': lid_pos,
            'tac_sum_N': tac_sum,
            'finite': bool(np.isfinite(q_full).all() and np.isfinite(bq).all() and np.isfinite(vec).all()),
        }
        return vec, info

    def reset(self, randomize=None, start_offset_world=None, mu=None):
        self.h.reset()
        use_rand = self.randomize if randomize is None else bool(randomize)

        if mu is not None:
            self._set_mu(mu)
        elif use_rand:
            self._set_mu(self.rng.uniform(self.rand_mu_range[0], self.rand_mu_range[1]))
        else:
            self._set_mu(0.80)

        target = np.zeros(self.n_dof, dtype=np.float32)
        if start_offset_world is not None:
            self.start_offset_world = np.asarray(start_offset_world, dtype=float)
            target[0:3] = (self.B_inv @ self.start_offset_world).astype(np.float32)
        elif use_rand:
            self.start_offset_world = self.rng.uniform(-self.rand_xyz_m, self.rand_xyz_m, size=3)
            target[0:3] = (self.B_inv @ self.start_offset_world).astype(np.float32)
            target[3:6] = self.rng.uniform(-self.rand_rot_rad, self.rand_rot_rad, size=3).astype(np.float32)
            target[6:] = self.rng.uniform(-self.rand_finger_rad, self.rand_finger_rad, size=self.n_dof - 6).astype(np.float32)
        else:
            self.start_offset_world = np.zeros(3, dtype=float)

        target = np.clip(target, self.lo + 1e-4, self.hi - 1e-4)

        # Apply randomized starting hand configuration immediately via FK + 1 short settle step
        if use_rand or start_offset_world is not None:
            q_full = self.h.state.joint_q.numpy().copy()
            q_full[self.h.action_indices] = target * self.h.signs
            self.h.state.joint_q.assign(q_full)
            self.h.state.joint_qd.zero_()
            newton.eval_fk(self.h.model, self.h.state.joint_q, self.h.state.joint_qd, self.h.state)

        self.cur_target = target.copy()
        self.h.set_targets(self.cur_target)
        self.h.advance(0.01, dt=self.sim_dt)

        self.step_count = 0
        self.unlocked_ever = False
        self.pre_unlock_max_lid = 0.0
        self.open_hold_steps = 0
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)

        obs, info = self._get_obs_and_state()
        self.prev_bolt = info['bolt_mm']
        self.prev_lid = info['lid_deg']
        self.prev_dist_bolt = float(np.linalg.norm(info['ix_pos'] - np.array([-0.167, 0.020, 0.094])))
        self.prev_dist_lid = float(np.linalg.norm(info['ix_pos'] - np.array([-0.153, -0.002, 0.092])))
        return obs

    def step(self, action):
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        q_now = np.asarray(self.h.observe()['joint_position'], dtype=np.float32)
        self.cur_target = np.clip(q_now + self.act_scale * act, self.lo + 1e-4, self.hi - 1e-4)
        self.prev_act = act.copy()
        self.h.set_targets(self.cur_target)
        self.h.advance(self.control_dt, dt=self.sim_dt)
        self.step_count += 1

        obs, info = self._get_obs_and_state()
        if not info['finite']:
            return np.zeros(self.obs_dim, dtype=np.float32), -20.0, True, {**info, 'success': False}

        bolt = info['bolt_mm']
        lid = info['lid_deg']
        if bolt > 8.0:
            self.unlocked_ever = True
        if not self.unlocked_ever:
            self.pre_unlock_max_lid = max(self.pre_unlock_max_lid, lid)

        # Shaped 2-stage reward: Stage 1 reach & slide bolt (>8 mm), Stage 2 reach & lift lid (>=60 deg)
        d_bolt = float(np.linalg.norm(info['ix_pos'] - np.array([-0.167, 0.020, 0.094])))
        d_lid = float(np.linalg.norm(info['ix_pos'] - np.array([-0.153, -0.002, 0.092])))

        rew = 0.0
        if not self.unlocked_ever:
            rew += 6.0 * (self.prev_dist_bolt - d_bolt)
            rew += 0.25 * (bolt - self.prev_bolt)
            rew += 0.04 * max(0.0, bolt)
            if bolt > 8.0:
                rew += 5.0  # one-time unlock bonus
        else:
            rew += 0.30  # stay-unlocked bonus
            if lid < 10.0:
                rew += 4.0 * (self.prev_dist_lid - d_lid)
            rew += 0.15 * (lid - self.prev_lid)
            rew += 0.02 * np.clip(lid, 0.0, 75.0)
            if lid >= 60.0:
                rew += 1.5

        # Gentle action smoothness penalty
        rew -= 0.005 * float(np.sum(act * act))

        if self.unlocked_ever and lid >= 60.0 and self.pre_unlock_max_lid < 3.0:
            self.open_hold_steps += 1
        else:
            self.open_hold_steps = 0
        self.prev_act = np.zeros(self.n_dof, dtype=np.float32)

        success = bool(self.open_hold_steps >= 15)  # >= 0.30 s continuous hold above 60 deg
        if success:
            rew += 15.0

        done = bool(success or self.step_count >= self.max_steps)

        self.prev_bolt = bolt
        self.prev_lid = lid
        self.prev_dist_bolt = d_bolt
        self.prev_dist_lid = d_lid

        info['success'] = success
        info['unlocked_ever'] = self.unlocked_ever
        info['pre_unlock_max_lid'] = self.pre_unlock_max_lid
        info['step'] = self.step_count
        return obs, float(rew), done, info

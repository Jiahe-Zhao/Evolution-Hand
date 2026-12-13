"""All-GPU batched Mineral v3 + Scene 16 (Latch) RL environment.

- Single-process multi-world Newton + SolverMuJoCo (separate_worlds=True, GPU).
- CUDA Graph captures all 80 physics substeps (dt=0.00025 s, 4000 Hz) + batched hand_pd.
- Zero-copy wp.to_torch() state/obs/reward/reset pipeline on CUDA.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mineral_paths import ROOT as _ROOT, DATA as _DATA


REPO_ROOT = Path(f"{_ROOT}")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts/nov20/ax50_latch16"))

# Must import ax50_hand_vnext (bootstraps ax50_visualskin) before newton/warp
from ax50_hand_vnext.prototype import PrototypeHand, DISTAL_FINGERS

import numpy as np
import torch
import warp as wp
import newton
from scipy.spatial.transform import Rotation as R
import latch_runtime

R_MOUNT = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
INIT_TIP = np.array([-0.128, 0.001, 0.130], dtype=np.float64)
BASE_MOUNT = INIT_TIP - np.array([-0.1111, -0.0277, 0.0], dtype=np.float64)
TIP_BODIES = ("link_1_2", "link_2_3", "link_3_3", "link_4_3", "link_5_3")
RAD2DEG = 57.29577951308232


@wp.kernel
def hand_pd_batched(
    q: wp.array(dtype=float),
    qd: wp.array(dtype=float),
    target: wp.array(dtype=float),
    force: wp.array(dtype=float),
    caps: wp.array(dtype=float),
    q_stride: int,
    dof_stride: int,
    hand_dof_count: int,
):
    w, i = wp.tid()
    if i >= hand_dof_count:
        return
    qi = w * q_stride + i
    di = w * dof_stride + i
    kp = float(4.0)
    kd = float(0.08)
    cap = caps[i]
    if i < 3:
        kp = 3000.0
        kd = 35.0
        cap = 30.0
    elif i < 6:
        kp = 20.0
        kd = 0.5
        cap = 2.0
    force[di] = wp.clamp(kp * (target[qi] - q[qi]) - kd * qd[di], -cap, cap)


def _add_latch_to_builder(b, meta):
    latch_runtime.OUT_DIR.mkdir(parents=True, exist_ok=True)
    latch_runtime.clean_latch_xml(latch_runtime.SRC_XML, latch_runtime.CLEAN_XML)
    b.default_joint_cfg.target_ke = 0.0
    b.default_joint_cfg.target_kd = 0.0
    from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
    if isinstance(b._shape_collision_filter_pairs, list):
        prev = list(b._shape_collision_filter_pairs)
        restored = _BuilderShapeCollisionFilterPairs()
        for pair in prev:
            restored.append(pair)
        b._shape_collision_filter_pairs = restored
    b.add_mjcf(str(latch_runtime.CLEAN_XML), collapse_fixed_joints=False)

    labels = [str(x) for x in b.body_label]
    joints = [str(x) for x in b.joint_label]
    meta["lid_body"] = next(i for i, n in enumerate(labels) if n.rsplit("/", 1)[-1] == "lid")
    meta["bolt_body"] = next(i for i, n in enumerate(labels) if n.rsplit("/", 1)[-1] == "bolt")

    for j, name in enumerate(joints):
        short = name.rsplit("/", 1)[-1]
        if short in ("slide_bolt", "lid_hinge"):
            q = int(b.joint_q_start[j])
            dof = int(b.joint_qd_start[j])
            b.joint_target_ke[dof] = 0.0
            b.joint_target_kd[dof] = 0.0
            b.joint_target_mode[dof] = newton.JointTargetMode.NONE
            if short == "slide_bolt":
                meta["slide_q"] = q
                meta["slide_dof"] = dof
            else:
                meta["lid_q"] = q
                meta["lid_dof"] = dof


def _build_template_builder(side="left", position=None, device="cuda:0"):
    """Build a single-world Mineral v3 + Latch16 ModelBuilder without finalizing."""
    quat = R.from_matrix(R_MOUNT).as_quat()
    pos = BASE_MOUNT if position is None else position
    meta = {}
    captured = {}
    orig_finalize = newton.ModelBuilder.finalize

    def fake_finalize(self, *args, **kwargs):
        captured["builder"] = self
        raise RuntimeError("CAPTURED_BUILDER")

    newton.ModelBuilder.finalize = fake_finalize
    hand_obj = None
    try:
        hand_obj = PrototypeHand.__new__(PrototypeHand)
        PrototypeHand.__init__(
            hand_obj,
            side=side,
            wrist="six_axis",
            coordination="pip_dip",
            pip_dip_ratio=0.65,
            mcp_lateral=True,
            finger_profile="anthro_v1",
            collision_surface="mineral_v3",
            position=pos,
            orientation=quat,
            iterations=10,
            device=device,
            scene_builder=lambda b: _add_latch_to_builder(b, meta),
        )
    except RuntimeError as e:
        if "CAPTURED_BUILDER" not in str(e):
            raise
    finally:
        newton.ModelBuilder.finalize = orig_finalize

    return captured["builder"], hand_obj, meta


class MineralV3Latch16GPUEnv:
    """Vectorized all-GPU Mineral v3 + Scene 16 environment."""

    def __init__(
        self,
        num_envs: int = 1024,
        side: str = "left",
        device: str = "cuda:0",
        sim_dt: float = 0.00025,
        substeps: int = 80,
        max_steps: int = 260,
        iterations: int = 10,
        nconmax: int = 512,
        njmax: int = 1024,
        rand_xyz_m: float = 0.012,
        rand_rot_rad: float = 0.03,
        rand_finger_rad: float = 0.04,
        seed: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.side = side
        self.device = device
        self.torch_device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.substeps = int(substeps)
        assert self.substeps % 2 == 0, "substeps must be even for ping-pong CUDA Graph"
        self.max_steps = int(max_steps)
        self.rand_xyz_m = float(rand_xyz_m)
        self.rand_rot_rad = float(rand_rot_rad)
        self.rand_finger_rad = float(rand_finger_rad)

        torch.manual_seed(seed)
        wp.init()

        # Pass 1: align Mineral v3 index fingertip (link_2_3) to INIT_TIP
        b_tmp, h_tmp, meta_tmp = _build_template_builder(side=side, position=BASE_MOUNT, device=device)
        m_tmp = b_tmp.finalize(device=device)
        s_tmp = m_tmp.state()
        newton.eval_fk(m_tmp, m_tmp.joint_q, m_tmp.joint_qd, s_tmp)
        body_names_1 = [str(n).rsplit("/", 1)[-1] for n in m_tmp.body_label]
        idx_tip = body_names_1.index("link_2_3")
        tip_pos_0 = s_tmp.body_q.numpy()[idx_tip, :3].astype(np.float64)
        correction = INIT_TIP - tip_pos_0
        mount_pos = BASE_MOUNT + correction
        del m_tmp, s_tmp, b_tmp

        # Pass 2: build aligned template and replicate N worlds
        single_b, h_meta, meta = _build_template_builder(side=side, position=mount_pos, device=device)
        wb = newton.ModelBuilder()
        wb.replicate(single_b, world_count=self.num_envs)
        self.model = wb.finalize(device=device)

        self.state = self.model.state()
        self.nxt = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.control = self.model.control()

        # Strides per world
        self.q_stride = int(self.model.joint_q.shape[0]) // self.num_envs
        self.dof_stride = int(self.model.joint_qd.shape[0]) // self.num_envs
        self.body_stride = int(self.model.body_count) // self.num_envs
        self.hand_dof_count = int(h_meta.hand_dof_count)

        # Action / joint conventions (from template)
        self.action_names = list(h_meta.action_names)
        self.n_all_act = len(self.action_names)
        self.action_indices_np = h_meta.action_indices.astype(np.int64)
        self.signs_np = h_meta.signs.astype(np.float32)

        # PIP -> DIP coupling indices (4 slaved DIP joints)
        self.pip_dip_ratio = 0.65
        dip_names = {f"digit_{d}_flex_3" for d in DISTAL_FINGERS}
        self.indep_mask_np = np.array([n not in dip_names for n in self.action_names], dtype=bool)
        self.indep_idx = torch.tensor(np.flatnonzero(self.indep_mask_np), dtype=torch.long, device=self.torch_device)
        self.pip_pairs = [
            (self.action_names.index(f"digit_{d}_flex_2"), self.action_names.index(f"digit_{d}_flex_3"))
            for d in DISTAL_FINGERS
        ]
        self.act_dim = int(self.indep_idx.numel())

        # Joint limits in canonical space (for all action_names)
        lo_raw = self.model.joint_limit_lower.numpy()[: self.dof_stride][self.action_indices_np] * self.signs_np
        hi_raw = self.model.joint_limit_upper.numpy()[: self.dof_stride][self.action_indices_np] * self.signs_np
        self.lo_all = torch.tensor(np.minimum(lo_raw, hi_raw), dtype=torch.float32, device=self.torch_device)
        self.hi_all = torch.tensor(np.maximum(lo_raw, hi_raw), dtype=torch.float32, device=self.torch_device)
        self.action_indices = torch.tensor(self.action_indices_np, dtype=torch.long, device=self.torch_device)
        self.signs = torch.tensor(self.signs_np, dtype=torch.float32, device=self.torch_device)

        # Action delta scales (for independent policy actions)
        act_scale = torch.full((self.act_dim,), 0.30, dtype=torch.float32, device=self.torch_device)
        act_scale[0:3] = 0.025  # wrist translation
        act_scale[3:6] = 0.040  # wrist rotation
        self.act_scale = act_scale

        # Body & latch joint indices within world 0
        body_names_w0 = [str(n).rsplit("/", 1)[-1] for n in self.model.body_label[: self.body_stride]]
        self.idx_tip = body_names_w0.index("link_2_3")
        self.tip_body_ids = torch.tensor([body_names_w0.index(b) for b in TIP_BODIES], dtype=torch.long, device=self.torch_device)
        self.bolt_body = int(meta["bolt_body"])
        self.lid_body = int(meta["lid_body"])
        self.slide_q = int(meta["slide_q"])
        self.lid_q = int(meta["lid_q"])

        # Initial reference tensors
        self.init_q_1 = wp.to_torch(self.state.joint_q).view(self.num_envs, self.q_stride)[0].clone()
        self.init_tip = wp.to_torch(self.state.body_q).view(self.num_envs, self.body_stride, 7)[0, self.idx_tip, :3].clone()

        # Wrist world-frame Jacobian B (3x3) for world-frame XYZ randomization
        q0_np = self.init_q_1.cpu().numpy()
        s_fk = self.model.state()
        q_fk_t = wp.to_torch(s_fk.joint_q).view(self.num_envs, self.q_stride)
        B_cols = []
        for k in range(3):
            q_fk_t[0].copy_(self.init_q_1)
            q_fk_t[0, int(self.action_indices_np[k])] += 0.001 * float(self.signs_np[k])
            newton.eval_fk(self.model, s_fk.joint_q, s_fk.joint_qd, s_fk)
            p1 = wp.to_torch(s_fk.body_q).view(self.num_envs, self.body_stride, 7)[0, self.idx_tip, :3]
            B_cols.append(((p1 - self.init_tip) / 0.001).cpu().numpy())
        del s_fk
        B_mat = np.array(B_cols, dtype=np.float32).T
        self.B_inv = torch.tensor(np.linalg.inv(B_mat), dtype=torch.float32, device=self.torch_device)

        # Targets & PD caps
        self.target = wp.clone(self.state.joint_q)
        self.caps = wp.array(
            [0.8 if n.startswith("digit_") else 1.0 for n in h_meta.joint_names],
            dtype=float,
            device=device,
        )

        # MuJoCo-Warp multi-world solver
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            separate_worlds=True,
            use_mujoco_cpu=False,
            use_mujoco_contacts=True,
            iterations=iterations,
            nconmax=nconmax,
            njmax=njmax,
            integrator="implicitfast",
        )

        # Warmup 2 substeps before CUDA Graph capture
        for _ in range(2):
            wp.launch(
                hand_pd_batched,
                dim=(self.num_envs, self.hand_dof_count),
                inputs=[
                    self.state.joint_q,
                    self.state.joint_qd,
                    self.target,
                    self.control.joint_f,
                    self.caps,
                    self.q_stride,
                    self.dof_stride,
                    self.hand_dof_count,
                ],
                device=device,
            )
            self.solver.step(self.state, self.nxt, self.control, None, self.sim_dt)
            self.state, self.nxt = self.nxt, self.state
        wp.synchronize()

        # Capture CUDA Graph for 1 full control step (80 substeps)
        with wp.ScopedCapture() as cap:
            for _ in range(self.substeps):
                wp.launch(
                    hand_pd_batched,
                    dim=(self.num_envs, self.hand_dof_count),
                    inputs=[
                        self.state.joint_q,
                        self.state.joint_qd,
                        self.target,
                        self.control.joint_f,
                        self.caps,
                        self.q_stride,
                        self.dof_stride,
                        self.hand_dof_count,
                    ],
                    device=device,
                )
                self.solver.step(self.state, self.nxt, self.control, None, self.sim_dt)
                self.state, self.nxt = self.nxt, self.state
        self.step_graph = cap.graph
        wp.synchronize()

        # Zero-copy PyTorch views of Warp buffers
        self.q_view = wp.to_torch(self.state.joint_q).view(self.num_envs, self.q_stride)
        self.qd_view = wp.to_torch(self.state.joint_qd).view(self.num_envs, self.dof_stride)
        self.bq_view = wp.to_torch(self.state.body_q).view(self.num_envs, self.body_stride, 7)
        self.target_view = wp.to_torch(self.target).view(self.num_envs, self.q_stride)

        # Per-env episode tracking buffers (all on GPU)
        N = self.num_envs
        D = self.torch_device
        self.cur_target_can = torch.zeros((N, self.n_all_act), dtype=torch.float32, device=D)
        self.step_count = torch.zeros(N, dtype=torch.int32, device=D)
        self.unlocked_ever = torch.zeros(N, dtype=torch.bool, device=D)
        self.pre_unlock_max_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.open_hold_steps = torch.zeros(N, dtype=torch.int32, device=D)
        self.prev_bolt = torch.zeros(N, dtype=torch.float32, device=D)
        self.prev_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.prev_dist_bolt = torch.zeros(N, dtype=torch.float32, device=D)
        self.prev_dist_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_ret = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_max_bolt = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_max_lid = torch.zeros(N, dtype=torch.float32, device=D)

        # Compute obs_dim
        obs0 = self.reset_all()
        self.obs_dim = int(obs0.shape[1])

    def _apply_canonical_targets(self, env_ids=None):
        """Enforce PIP->DIP coupling and write canonical targets into self.target_view."""
        if env_ids is None:
            t = self.cur_target_can
            for pip_i, dip_i in self.pip_pairs:
                t[:, dip_i] = torch.clamp(self.pip_dip_ratio * t[:, pip_i], self.lo_all[dip_i], self.hi_all[dip_i])
            self.target_view[:, self.action_indices] = t * self.signs
        else:
            t = self.cur_target_can[env_ids]
            for pip_i, dip_i in self.pip_pairs:
                t[:, dip_i] = torch.clamp(self.pip_dip_ratio * t[:, pip_i], self.lo_all[dip_i], self.hi_all[dip_i])
            self.cur_target_can[env_ids] = t
            self.target_view[env_ids.unsqueeze(1), self.action_indices.unsqueeze(0)] = t * self.signs

    def reset_idx(self, env_ids: torch.Tensor):
        m = int(env_ids.numel())
        if m == 0:
            return
        D = self.torch_device
        q_new = self.init_q_1.unsqueeze(0).expand(m, -1).clone()

        # Domain randomization on wrist XYZ, wrist rot, finger joints
        if self.rand_xyz_m > 0:
            off_w = (torch.rand((m, 3), device=D) * 2.0 - 1.0) * self.rand_xyz_m
            dq_xyz = off_w @ self.B_inv.T  # canonical wrist translation delta
            q_new[:, self.action_indices[0:3]] += dq_xyz * self.signs[0:3]
        if self.rand_rot_rad > 0:
            dq_rot = (torch.rand((m, 3), device=D) * 2.0 - 1.0) * self.rand_rot_rad
            q_new[:, self.action_indices[3:6]] += dq_rot * self.signs[3:6]
        if self.rand_finger_rad > 0:
            dq_f = (torch.rand((m, self.n_all_act - 6), device=D) * 2.0 - 1.0) * self.rand_finger_rad
            q_new[:, self.action_indices[6:]] += dq_f * self.signs[6:]

        # Clamp hand joints to canonical limits
        q_can = q_new[:, self.action_indices] * self.signs
        q_can = torch.clamp(q_can, self.lo_all, self.hi_all)
        for pip_i, dip_i in self.pip_pairs:
            q_can[:, dip_i] = torch.clamp(self.pip_dip_ratio * q_can[:, pip_i], self.lo_all[dip_i], self.hi_all[dip_i])
        q_new[:, self.action_indices] = q_can * self.signs

        # Reset latch joints to closed (0)
        q_new[:, self.slide_q] = 0.0
        q_new[:, self.lid_q] = 0.0

        self.q_view[env_ids] = q_new
        self.qd_view[env_ids] = 0.0
        self.cur_target_can[env_ids] = q_can
        self._apply_canonical_targets(env_ids)

        # Recompute FK for updated states
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

        # Reset per-env counters
        self.step_count[env_ids] = 0
        self.unlocked_ever[env_ids] = False
        self.pre_unlock_max_lid[env_ids] = 0.0
        self.open_hold_steps[env_ids] = 0
        self.ep_ret[env_ids] = 0.0
        self.ep_max_bolt[env_ids] = 0.0
        self.ep_max_lid[env_ids] = 0.0

        ix_pos = self.bq_view[env_ids, self.idx_tip, :3]
        bolt_pos = self.bq_view[env_ids, self.bolt_body, :3]
        lid_pos = self.bq_view[env_ids, self.lid_body, :3]
        self.prev_bolt[env_ids] = self.q_view[env_ids, self.slide_q] * 1000.0
        self.prev_lid[env_ids] = self.q_view[env_ids, self.lid_q] * RAD2DEG
        self.prev_dist_bolt[env_ids] = torch.linalg.norm(ix_pos - bolt_pos, dim=-1)
        self.prev_dist_lid[env_ids] = torch.linalg.norm(ix_pos - lid_pos, dim=-1)

    def reset_all(self):
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.torch_device)
        self.reset_idx(all_ids)
        return self.get_obs()

    def get_obs(self) -> torch.Tensor:
        q_can = self.q_view[:, self.action_indices] * self.signs
        qd_can = torch.clamp(self.qd_view[:, self.action_indices] * self.signs, -10.0, 10.0) * 0.1
        tips = (self.bq_view[:, self.tip_body_ids, :3] - self.init_tip) * 10.0  # (N, 5, 3)
        ix_pos = self.bq_view[:, self.idx_tip, :3]
        bolt_pos = self.bq_view[:, self.bolt_body, :3]
        lid_pos = self.bq_view[:, self.lid_body, :3]

        bolt_mm = self.q_view[:, self.slide_q] * 1000.0
        lid_rad = self.q_view[:, self.lid_q]
        unlocked_now = (bolt_mm > 8.0).float()
        time_left = 1.0 - self.step_count.float() / float(self.max_steps)

        obs = torch.cat(
            [
                q_can,                                  # 31
                qd_can,                                 # 31
                tips.reshape(self.num_envs, -1),        # 15
                (bolt_pos - self.init_tip) * 10.0,      # 3
                (lid_pos - self.init_tip) * 10.0,       # 3
                (bolt_pos - ix_pos) * 10.0,             # 3
                (lid_pos - ix_pos) * 10.0,              # 3
                (bolt_mm / 15.0).unsqueeze(-1),         # 1
                (lid_rad / 1.4).unsqueeze(-1),          # 1
                unlocked_now.unsqueeze(-1),             # 1
                self.unlocked_ever.float().unsqueeze(-1),  # 1
                time_left.unsqueeze(-1),                # 1
                self.cur_target_can[:, self.indep_idx], # 27
            ],
            dim=-1,
        )
        return torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    def step(self, raw_act: torch.Tensor):
        """Step all N worlds by 1 control step (80 physics substeps via CUDA Graph).

        Returns: obs, reward, terminated, truncated, extras
        """
        act_clipped = torch.clamp(raw_act, -1.0, 1.0)

        # Delta-target around live canonical joint position
        q_can = self.q_view[:, self.action_indices] * self.signs
        indep_target = q_can[:, self.indep_idx] + act_clipped * self.act_scale
        self.cur_target_can[:, self.indep_idx] = torch.clamp(
            indep_target, self.lo_all[self.indep_idx], self.hi_all[self.indep_idx]
        )
        self._apply_canonical_targets()

        # Launch 80-substep CUDA Graph
        wp.capture_launch(self.step_graph)

        self.step_count += 1

        # Read post-step state (zero-copy GPU)
        bolt_mm = self.q_view[:, self.slide_q] * 1000.0
        lid_deg = self.q_view[:, self.lid_q] * RAD2DEG
        ix_pos = self.bq_view[:, self.idx_tip, :3]
        bolt_pos = self.bq_view[:, self.bolt_body, :3]
        lid_pos = self.bq_view[:, self.lid_body, :3]
        dist_bolt = torch.linalg.norm(ix_pos - bolt_pos, dim=-1)
        dist_lid = torch.linalg.norm(ix_pos - lid_pos, dim=-1)

        finite = (
            torch.isfinite(self.q_view).all(dim=-1)
            & torch.isfinite(self.qd_view).all(dim=-1)
            & torch.isfinite(bolt_pos).all(dim=-1)
        )

        # Update pre-unlock lid tracking BEFORE setting unlocked_ever
        unlocked_ever_before = self.unlocked_ever.clone()
        pre_mask = ~unlocked_ever_before
        self.pre_unlock_max_lid = torch.where(
            pre_mask, torch.maximum(self.pre_unlock_max_lid, lid_deg), self.pre_unlock_max_lid
        )
        unlocked_now = bolt_mm > 8.0
        unlocked_event = unlocked_now & (~unlocked_ever_before)
        self.unlocked_ever = unlocked_ever_before | unlocked_now

        # Hold counter
        open_ok = self.unlocked_ever & (lid_deg >= 60.0) & (self.pre_unlock_max_lid < 3.0)
        self.open_hold_steps = torch.where(open_ok, self.open_hold_steps + 1, torch.zeros_like(self.open_hold_steps))

        # Rough two-stage reward (one-shot unlock event, no stay bonus)
        rew_s1 = (
            6.0 * (self.prev_dist_bolt - dist_bolt)
            + 0.25 * (bolt_mm - self.prev_bolt)
            + 0.04 * torch.clamp(bolt_mm, min=0.0)
            + 5.0 * unlocked_event.float()
        )
        rew_s2 = (
            4.0 * (self.prev_dist_lid - dist_lid) * (lid_deg < 10.0).float()
            + 0.15 * (lid_deg - self.prev_lid)
            + 0.02 * torch.clamp(lid_deg, 0.0, 75.0)
            + 1.5 * (lid_deg >= 60.0).float()
        )
        rew = torch.where(unlocked_ever_before, rew_s2, rew_s1)
        rew = rew - 0.005 * (act_clipped * act_clipped).sum(dim=-1)

        success = open_ok & (self.open_hold_steps >= 15)
        rew = torch.where(success, rew + 15.0, rew)
        rew = torch.where(finite, rew, torch.full_like(rew, -20.0))

        terminated = success | (~finite)
        truncated = (self.step_count >= self.max_steps) & (~terminated)
        done = terminated | truncated

        # Update trackers
        self.prev_bolt = bolt_mm
        self.prev_lid = lid_deg
        self.prev_dist_bolt = dist_bolt
        self.prev_dist_lid = dist_lid
        self.ep_ret += rew
        self.ep_max_bolt = torch.maximum(self.ep_max_bolt, bolt_mm)
        self.ep_max_lid = torch.maximum(self.ep_max_lid, lid_deg)

        # Capture terminal obs BEFORE auto-reset (for proper truncation bootstrap)
        terminal_obs = self.get_obs()

        extras = {}
        if done.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            extras["done_count"] = int(done_ids.numel())
            extras["ep_ret"] = self.ep_ret[done_ids].clone()
            extras["ep_success"] = success[done_ids].float().clone()
            extras["ep_unlocked"] = self.unlocked_ever[done_ids].float().clone()
            extras["ep_max_bolt"] = self.ep_max_bolt[done_ids].clone()
            extras["ep_max_lid"] = self.ep_max_lid[done_ids].clone()
            extras["ep_nonfinite"] = (~finite[done_ids]).float().clone()
            self.reset_idx(done_ids)

        obs = self.get_obs()
        extras["terminal_obs"] = terminal_obs
        return obs, rew, terminated, truncated, extras

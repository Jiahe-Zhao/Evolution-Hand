"""All-GPU batched Mineral v3 + Scene 16 (Latch) RL environment v2.

Upgrades over v1:
- MuJoCo-Warp native Implicit PD (JointTargetMode.POSITION + implicitfast), enabling
  20 substeps @ dt=0.001 s (1000 Hz) for ~3-4x higher throughput.
- Batched GPU Tactile (32D: 8 key hand bodies x [fx, fy, fz, |f|]) inside CUDA Graph.
- Exact per-substep penetration (mm) & self-contact force (N) audit inside CUDA Graph.
- Anti-farming progress reward + physical compliance penalties & strict phys_pass metric.
"""
import sys
from pathlib import Path

REPO_ROOT = Path("/home/zjh/ax50_hand_vnext_20261205")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts/nov20/ax50_latch16"))

from ax50_hand_vnext.prototype import PrototypeHand, DISTAL_FINGERS

import numpy as np
import torch
import warp as wp
if "/home/zjh/mineral_v3_rl_multi5" not in sys.path: sys.path.insert(0, "/home/zjh/mineral_v3_rl_multi5")
from p0_mjcf_patch import apply_p0_builder_excludes, apply_p0_mjw_physics
import newton
from scipy.spatial.transform import Rotation as R
import latch_runtime

R_MOUNT = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
INIT_TIP = np.array([-0.128, 0.001, 0.130], dtype=np.float64)
BASE_MOUNT = INIT_TIP - np.array([-0.1111, -0.0277, 0.0], dtype=np.float64)
TIP_BODIES = ("link_1_2", "link_2_3", "link_3_3", "link_4_3", "link_5_3")
TACTILE_BODIES = (
    "link_0_0",
    "link_1_2",
    "link_2_1",
    "link_2_2",
    "link_2_3",
    "link_3_3",
    "link_4_3",
    "link_5_3",
)
N_TACTILE = len(TACTILE_BODIES)
RAD2DEG = 57.29577951308232
LID_LIP = (-0.153, -0.002, 0.092)


@wp.kernel
def zero_step_buffers_kernel(
    tactile_sum: wp.array2d(dtype=wp.vec3),
    tactile_load: wp.array2d(dtype=float),
    step_max_pen_mm: wp.array(dtype=float),
    step_max_self_n: wp.array(dtype=float),
):
    w = wp.tid()
    step_max_pen_mm[w] = 0.0
    step_max_self_n[w] = 0.0
    for s in range(8):
        tactile_sum[w, s] = wp.vec3(0.0, 0.0, 0.0)
        tactile_load[w, s] = 0.0


@wp.kernel
def tactile_and_audit_substep_kernel(
    nacon: wp.array(dtype=int),
    c_worldid: wp.array(dtype=int),
    c_geom: wp.array(dtype=wp.vec2i),
    c_dist: wp.array(dtype=float),
    c_dim: wp.array(dtype=int),
    c_frame: wp.array(dtype=wp.mat33f),
    c_efc_addr: wp.array2d(dtype=int),
    efc_force: wp.array2d(dtype=float),
    geom_bodyid: wp.array(dtype=int),
    body_is_hand: wp.array(dtype=int),
    body_tactile_slot: wp.array(dtype=int),
    tactile_sum: wp.array2d(dtype=wp.vec3),
    tactile_load: wp.array2d(dtype=float),
    step_max_pen_mm: wp.array(dtype=float),
    step_max_self_n: wp.array(dtype=float),
):
    c = wp.tid()
    if c >= nacon[0]:
        return
    w = c_worldid[c]
    g = c_geom[c]
    b0 = geom_bodyid[g[0]]
    b1 = geom_bodyid[g[1]]
    h0 = body_is_hand[b0]
    h1 = body_is_hand[b1]
    if h0 == 0 and h1 == 0:
        return

    # Penetration depth (negative dist = penetration)
    pen_mm = wp.max(0.0, -c_dist[c] * 1000.0)
    if pen_mm > 0.0:
        wp.atomic_max(step_max_pen_mm, w, pen_mm)

    # Contact force from MuJoCo efc_force
    addr = c_efc_addr[c, 0]
    if addr < 0:
        return
    fn = efc_force[w, addr]
    ft1 = float(0.0)
    ft2 = float(0.0)
    if c_dim[c] >= 3:
        ft1 = efc_force[w, addr + 1]
        ft2 = efc_force[w, addr + 2]
    f_norm = wp.sqrt(fn * fn + ft1 * ft1 + ft2 * ft2)
    if f_norm <= 1.0e-7:
        return

    if h0 == 1 and h1 == 1:
        # Hand-vs-hand self-contact
        wp.atomic_max(step_max_self_n, w, f_norm)
        return

    # External hand contact -> rotate contact-frame force to world frame
    # MuJoCo contact.frame rows are (normal, tangent1, tangent2)
    fr = c_frame[c]
    f_world = wp.vec3(
        fr[0, 0] * fn + fr[1, 0] * ft1 + fr[2, 0] * ft2,
        fr[0, 1] * fn + fr[1, 1] * ft1 + fr[2, 1] * ft2,
        fr[0, 2] * fn + fr[1, 2] * ft1 + fr[2, 2] * ft2,
    )
    if h0 == 1:
        slot = body_tactile_slot[b0]
        if slot >= 0:
            wp.atomic_add(tactile_sum, w, slot, -f_world)
            wp.atomic_add(tactile_load, w, slot, f_norm)
    else:
        slot = body_tactile_slot[b1]
        if slot >= 0:
            wp.atomic_add(tactile_sum, w, slot, f_world)
            wp.atomic_add(tactile_load, w, slot, f_norm)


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

    b = captured["builder"]
    # Configure native MuJoCo Implicit PD actuators on all hand DoFs
    for i in range(hand_obj.hand_dof_count):
        if i < 3:
            b.joint_target_ke[i] = 3000.0
            b.joint_target_kd[i] = 35.0
            b.joint_effort_limit[i] = 30.0
        elif i < 6:
            b.joint_target_ke[i] = 20.0
            b.joint_target_kd[i] = 0.5
            b.joint_effort_limit[i] = 2.0
        else:
            b.joint_target_ke[i] = 4.0
            b.joint_target_kd[i] = 0.08
            b.joint_effort_limit[i] = 0.8 if hand_obj.joint_names[i].startswith("digit_") else 1.0
        b.joint_target_mode[i] = newton.JointTargetMode.POSITION

    return b, hand_obj, meta


class MineralV3Latch16GPUEnvV2:
    """Vectorized all-GPU Mineral v3 + Scene 16 environment (Implicit PD + Tactile + Audit)."""

    def __init__(
        self,
        num_envs: int = 2048,
        side: str = "left",
        device: str = "cuda:0",
        sim_dt: float = 0.001,
        substeps: int = 20,
        max_steps: int = 260,
        iterations: int = 10,
        nconmax: int = 512,
        njmax: int = 1024,
        use_tactile: bool = True,
        rand_xyz_m: float = 0.012,
        rand_rot_rad: float = 0.03,
        rand_finger_rad: float = 0.04,
        seed: int = 0,
        p0_physics: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.side = side
        self.device = device
        self.torch_device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.substeps = int(substeps)
        assert self.substeps % 2 == 0, "substeps must be even for ping-pong CUDA Graph"
        self.max_steps = int(max_steps)
        self.use_tactile = bool(use_tactile)
        self.rand_xyz_m = float(rand_xyz_m)
        self.rand_rot_rad = float(rand_rot_rad)
        self.rand_finger_rad = float(rand_finger_rad)
        self.p0_physics = bool(p0_physics)

        torch.manual_seed(seed)
        wp.init()

        # Pass 1: align Mineral v3 index fingertip (link_2_3) to INIT_TIP
        b_tmp, _, _ = _build_template_builder(side=side, position=BASE_MOUNT, device=device)
        m_tmp = b_tmp.finalize(device=device)
        s_tmp = m_tmp.state()
        newton.eval_fk(m_tmp, m_tmp.joint_q, m_tmp.joint_qd, s_tmp)
        body_names_1 = [str(n).rsplit("/", 1)[-1] for n in m_tmp.body_label]
        idx_tip = body_names_1.index("link_2_3")
        tip_pos_0 = s_tmp.body_q.numpy()[idx_tip, :3].astype(np.float64)
        mount_pos = BASE_MOUNT + (INIT_TIP - tip_pos_0)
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

        self.q_stride = int(self.model.joint_q.shape[0]) // self.num_envs
        self.dof_stride = int(self.model.joint_qd.shape[0]) // self.num_envs
        self.body_stride = int(self.model.body_count) // self.num_envs
        self.hand_dof_count = int(h_meta.hand_dof_count)

        # Action conventions + PIP->DIP coupling
        self.action_names = list(h_meta.action_names)
        self.n_all_act = len(self.action_names)
        self.action_indices_np = h_meta.action_indices.astype(np.int64)
        self.signs_np = h_meta.signs.astype(np.float32)

        self.pip_dip_ratio = 0.65
        dip_names = {f"digit_{d}_flex_3" for d in DISTAL_FINGERS}
        self.indep_mask_np = np.array([n not in dip_names for n in self.action_names], dtype=bool)
        self.indep_idx = torch.tensor(np.flatnonzero(self.indep_mask_np), dtype=torch.long, device=self.torch_device)
        self.pip_pairs = [
            (self.action_names.index(f"digit_{d}_flex_2"), self.action_names.index(f"digit_{d}_flex_3"))
            for d in DISTAL_FINGERS
        ]
        self.act_dim = int(self.indep_idx.numel())

        lo_raw = self.model.joint_limit_lower.numpy()[: self.dof_stride][self.action_indices_np] * self.signs_np
        hi_raw = self.model.joint_limit_upper.numpy()[: self.dof_stride][self.action_indices_np] * self.signs_np
        self.lo_all = torch.tensor(np.minimum(lo_raw, hi_raw), dtype=torch.float32, device=self.torch_device)
        self.hi_all = torch.tensor(np.maximum(lo_raw, hi_raw), dtype=torch.float32, device=self.torch_device)
        self.action_indices = torch.tensor(self.action_indices_np, dtype=torch.long, device=self.torch_device)
        self.signs = torch.tensor(self.signs_np, dtype=torch.float32, device=self.torch_device)

        act_scale = torch.full((self.act_dim,), 0.30, dtype=torch.float32, device=self.torch_device)
        act_scale[0:3] = 0.010
        act_scale[3:6] = 0.040
        self.act_scale = act_scale

        # Body & latch indices
        body_names_w0 = [str(n).rsplit("/", 1)[-1] for n in self.model.body_label[: self.body_stride]]
        self.idx_tip = body_names_w0.index("link_2_3")
        self.tip_body_ids = torch.tensor([body_names_w0.index(b) for b in TIP_BODIES], dtype=torch.long, device=self.torch_device)
        self.bolt_body = int(meta["bolt_body"])
        self.lid_body = int(meta["lid_body"])
        self.slide_q = int(meta["slide_q"])
        self.lid_q = int(meta["lid_q"])

        self.init_q_1 = wp.to_torch(self.state.joint_q).view(self.num_envs, self.q_stride)[0].clone()
        self.init_tip = wp.to_torch(self.state.body_q).view(self.num_envs, self.body_stride, 7)[0, self.idx_tip, :3].clone()

        # Wrist Jacobian B (3x3) for world-frame XYZ randomization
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
        self.B_inv = torch.tensor(np.linalg.inv(np.array(B_cols, dtype=np.float32).T), dtype=torch.float32, device=self.torch_device)

        # MuJoCo-Warp solver (Implicit PD via implicitfast)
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
        if self.p0_physics:
            apply_p0_mjw_physics(self.solver, self.hand_dof_count)

        # Build MuJoCo body -> hand/tactile slot lookup tables on GPU
        nbody = self.solver.mj_model.nbody
        is_hand = np.zeros(nbody, dtype=np.int32)
        tac_slot = np.full(nbody, -1, dtype=np.int32)
        for bi in range(nbody):
            bname = self.solver.mj_model.body(bi).name
            if bname.startswith("_ax50_"):
                is_hand[bi] = 1
                for si, tb in enumerate(TACTILE_BODIES):
                    if bname.endswith("_" + tb):
                        tac_slot[bi] = si
                        break
        assert (tac_slot >= 0).sum() == N_TACTILE, f"Expected {N_TACTILE} tactile bodies, matched {(tac_slot >= 0).sum()}"
        self.mjw_body_is_hand = wp.array(is_hand, dtype=int, device=device)
        self.mjw_body_tactile_slot = wp.array(tac_slot, dtype=int, device=device)

        # GPU buffers for per-step tactile & substep audit
        self.tactile_sum_wp = wp.zeros((self.num_envs, N_TACTILE), dtype=wp.vec3, device=device)
        self.tactile_load_wp = wp.zeros((self.num_envs, N_TACTILE), dtype=float, device=device)
        self.step_max_pen_wp = wp.zeros(self.num_envs, dtype=float, device=device)
        self.step_max_self_wp = wp.zeros(self.num_envs, dtype=float, device=device)

        # Zero-copy PyTorch views
        self.q_view = wp.to_torch(self.state.joint_q).view(self.num_envs, self.q_stride)
        self.qd_view = wp.to_torch(self.state.joint_qd).view(self.num_envs, self.dof_stride)
        self.bq_view = wp.to_torch(self.state.body_q).view(self.num_envs, self.body_stride, 7)
        self.target_view = wp.to_torch(self.control.joint_target_q).view(self.num_envs, self.q_stride)
        self.tactile_sum_t = wp.to_torch(self.tactile_sum_wp)       # (N, 8, 3)
        self.tactile_load_t = wp.to_torch(self.tactile_load_wp)     # (N, 8)
        self.step_max_pen_t = wp.to_torch(self.step_max_pen_wp)     # (N,)
        self.step_max_self_t = wp.to_torch(self.step_max_self_wp)   # (N,)

        # Initialize target_view to initial q before warmup
        self.target_view.copy_(self.q_view)

        mjw_d = self.solver.mjw_data
        mjw_m = self.solver.mjw_model
        max_contacts = int(mjw_d.contact.dist.shape[0])

        # Warmup 2 substeps + audit kernel before CUDA Graph capture
        wp.launch(
            zero_step_buffers_kernel,
            dim=self.num_envs,
            inputs=[self.tactile_sum_wp, self.tactile_load_wp, self.step_max_pen_wp, self.step_max_self_wp],
            device=device,
        )
        for _ in range(2):
            self.solver.step(self.state, self.nxt, self.control, None, self.sim_dt)
            self.state, self.nxt = self.nxt, self.state
            wp.launch(
                tactile_and_audit_substep_kernel,
                dim=max_contacts,
                inputs=[
                    mjw_d.nacon,
                    mjw_d.contact.worldid,
                    mjw_d.contact.geom,
                    mjw_d.contact.dist,
                    mjw_d.contact.dim,
                    mjw_d.contact.frame,
                    mjw_d.contact.efc_address,
                    mjw_d.efc.force,
                    mjw_m.geom_bodyid,
                    self.mjw_body_is_hand,
                    self.mjw_body_tactile_slot,
                    self.tactile_sum_wp,
                    self.tactile_load_wp,
                    self.step_max_pen_wp,
                    self.step_max_self_wp,
                ],
                device=device,
            )
        wp.synchronize()

        # Capture CUDA Graph: zero buffers -> substeps x (implicit PD solver.step + tactile/audit)
        with wp.ScopedCapture() as cap:
            wp.launch(
                zero_step_buffers_kernel,
                dim=self.num_envs,
                inputs=[self.tactile_sum_wp, self.tactile_load_wp, self.step_max_pen_wp, self.step_max_self_wp],
                device=device,
            )
            for _ in range(self.substeps):
                self.solver.step(self.state, self.nxt, self.control, None, self.sim_dt)
                self.state, self.nxt = self.nxt, self.state
                wp.launch(
                    tactile_and_audit_substep_kernel,
                    dim=max_contacts,
                    inputs=[
                        mjw_d.nacon,
                        mjw_d.contact.worldid,
                        mjw_d.contact.geom,
                        mjw_d.contact.dist,
                        mjw_d.contact.dim,
                        mjw_d.contact.frame,
                        mjw_d.contact.efc_address,
                        mjw_d.efc.force,
                        mjw_m.geom_bodyid,
                        self.mjw_body_is_hand,
                        self.mjw_body_tactile_slot,
                        self.tactile_sum_wp,
                        self.tactile_load_wp,
                        self.step_max_pen_wp,
                        self.step_max_self_wp,
                    ],
                    device=device,
                )
        self.step_graph = cap.graph
        wp.synchronize()

        # Per-env episode trackers
        N = self.num_envs
        D = self.torch_device
        self.cur_target_can = torch.zeros((N, self.n_all_act), dtype=torch.float32, device=D)
        self.prev_act = torch.zeros((N, self.act_dim), dtype=torch.float32, device=D)
        self.step_count = torch.zeros(N, dtype=torch.int32, device=D)
        self.unlocked_ever = torch.zeros(N, dtype=torch.bool, device=D)
        self.lid_cracked = torch.zeros(N, dtype=torch.bool, device=D)
        self.lid_lip_target = torch.tensor(LID_LIP, dtype=torch.float32, device=D)
        self.pre_unlock_max_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.open_hold_steps = torch.zeros(N, dtype=torch.int32, device=D)
        self.prev_bolt = torch.zeros(N, dtype=torch.float32, device=D)
        self.prev_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.prev_dist_bolt = torch.zeros(N, dtype=torch.float32, device=D)
        self.prev_dist_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_ret = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_max_bolt = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_max_lid = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_max_pen_mm = torch.zeros(N, dtype=torch.float32, device=D)
        self.ep_max_self_n = torch.zeros(N, dtype=torch.float32, device=D)
        self.last_tactile_obs = torch.zeros((N, N_TACTILE * 4), dtype=torch.float32, device=D)

        obs0 = self.reset_all()
        self.obs_dim = int(obs0.shape[1])

    def _apply_canonical_targets(self, env_ids=None):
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

        if self.rand_xyz_m > 0:
            off_w = (torch.rand((m, 3), device=D) * 2.0 - 1.0) * self.rand_xyz_m
            q_new[:, self.action_indices[0:3]] += (off_w @ self.B_inv.T) * self.signs[0:3]
        if self.rand_rot_rad > 0:
            dq_rot = (torch.rand((m, 3), device=D) * 2.0 - 1.0) * self.rand_rot_rad
            q_new[:, self.action_indices[3:6]] += dq_rot * self.signs[3:6]
        if self.rand_finger_rad > 0:
            dq_f = (torch.rand((m, self.n_all_act - 6), device=D) * 2.0 - 1.0) * self.rand_finger_rad
            q_new[:, self.action_indices[6:]] += dq_f * self.signs[6:]

        q_can = torch.clamp(q_new[:, self.action_indices] * self.signs, self.lo_all, self.hi_all)
        for pip_i, dip_i in self.pip_pairs:
            q_can[:, dip_i] = torch.clamp(self.pip_dip_ratio * q_can[:, pip_i], self.lo_all[dip_i], self.hi_all[dip_i])
        q_new[:, self.action_indices] = q_can * self.signs
        q_new[:, self.slide_q] = 0.0
        q_new[:, self.lid_q] = 0.0

        self.q_view[env_ids] = q_new
        self.qd_view[env_ids] = 0.0
        self.cur_target_can[env_ids] = q_can
        self._apply_canonical_targets(env_ids)

        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

        self.prev_act[env_ids] = 0.0
        self.step_count[env_ids] = 0
        self.unlocked_ever[env_ids] = False
        self.lid_cracked[env_ids] = False
        self.pre_unlock_max_lid[env_ids] = 0.0
        self.open_hold_steps[env_ids] = 0
        self.ep_ret[env_ids] = 0.0
        self.ep_max_bolt[env_ids] = 0.0
        self.ep_max_lid[env_ids] = 0.0
        self.ep_max_pen_mm[env_ids] = 0.0
        self.ep_max_self_n[env_ids] = 0.0
        self.last_tactile_obs[env_ids] = 0.0

        ix_pos = self.bq_view[env_ids, self.idx_tip, :3]
        bolt_pos = self.bq_view[env_ids, self.bolt_body, :3]
        lid_pos = self.bq_view[env_ids, self.lid_body, :3]
        self.prev_bolt[env_ids] = self.q_view[env_ids, self.slide_q] * 1000.0
        self.prev_lid[env_ids] = self.q_view[env_ids, self.lid_q] * RAD2DEG
        self.prev_dist_bolt[env_ids] = torch.linalg.norm(ix_pos - bolt_pos, dim=-1)
        self.prev_dist_lid[env_ids] = torch.linalg.norm(ix_pos - self.lid_lip_target, dim=-1)

    def reset_all(self):
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.torch_device)
        self.reset_idx(all_ids)
        return self.get_obs()

    def get_obs(self) -> torch.Tensor:
        q_can = self.q_view[:, self.action_indices] * self.signs
        qd_can = torch.clamp(self.qd_view[:, self.action_indices] * self.signs, -10.0, 10.0) * 0.1
        tips = (self.bq_view[:, self.tip_body_ids, :3] - self.init_tip) * 10.0
        ix_pos = self.bq_view[:, self.idx_tip, :3]
        bolt_pos = self.bq_view[:, self.bolt_body, :3]
        lid_pos = self.bq_view[:, self.lid_body, :3]

        bolt_mm = self.q_view[:, self.slide_q] * 1000.0
        lid_rad = self.q_view[:, self.lid_q]
        unlocked_now = (bolt_mm > 8.0).float()
        time_left = 1.0 - self.step_count.float() / float(self.max_steps)

        parts = [
            q_can,                                      # 31
            qd_can,                                     # 31
            tips.reshape(self.num_envs, -1),            # 15
            (bolt_pos - self.init_tip) * 10.0,          # 3
            (lid_pos - self.init_tip) * 10.0,           # 3
            (bolt_pos - ix_pos) * 10.0,                 # 3
            (lid_pos - ix_pos) * 10.0,                  # 3
            (bolt_mm / 15.0).unsqueeze(-1),             # 1
            (lid_rad / 1.4).unsqueeze(-1),              # 1
            unlocked_now.unsqueeze(-1),                 # 1
            self.unlocked_ever.float().unsqueeze(-1),   # 1
            time_left.unsqueeze(-1),                    # 1
            self.cur_target_can[:, self.indep_idx],     # 27
        ]
        if self.use_tactile:
            parts.append(self.last_tactile_obs)         # 32
        obs = torch.cat(parts, dim=-1)
        return torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    def step(self, raw_act: torch.Tensor):
        act_clipped = torch.clamp(raw_act, -1.0, 1.0)
        q_can = self.q_view[:, self.action_indices] * self.signs
        indep_target = q_can[:, self.indep_idx] + act_clipped * self.act_scale
        self.cur_target_can[:, self.indep_idx] = torch.clamp(
            indep_target, self.lo_all[self.indep_idx], self.hi_all[self.indep_idx]
        )
        self._apply_canonical_targets()

        # Run full control step (substeps x Implicit PD + tactile + substep audit) in 1 CUDA Graph
        wp.capture_launch(self.step_graph)
        self.step_count += 1

        # Mean tactile force over substeps (N, 8, 3) & (N, 8, 1) -> scaled/clipped (N, 32)
        inv_sub = 1.0 / float(self.substeps)
        tac_f = self.tactile_sum_t * inv_sub
        tac_l = (self.tactile_load_t * inv_sub).unsqueeze(-1)
        self.last_tactile_obs = torch.clamp(torch.cat([tac_f, tac_l], dim=-1).reshape(self.num_envs, -1) * 0.2, -5.0, 5.0)

        # Substep physical audit peaks
        step_pen = self.step_max_pen_t
        step_self = self.step_max_self_t
        self.ep_max_pen_mm = torch.maximum(self.ep_max_pen_mm, step_pen)
        self.ep_max_self_n = torch.maximum(self.ep_max_self_n, step_self)

        bolt_mm = self.q_view[:, self.slide_q] * 1000.0
        lid_deg = self.q_view[:, self.lid_q] * RAD2DEG
        ix_pos = self.bq_view[:, self.idx_tip, :3]
        bolt_pos = self.bq_view[:, self.bolt_body, :3]
        lid_pos = self.bq_view[:, self.lid_body, :3]
        dist_bolt = torch.linalg.norm(ix_pos - bolt_pos, dim=-1)
        dist_lid = torch.linalg.norm(ix_pos - self.lid_lip_target, dim=-1)

        finite = (
            torch.isfinite(self.q_view).all(dim=-1)
            & torch.isfinite(self.qd_view).all(dim=-1)
            & torch.isfinite(bolt_pos).all(dim=-1)
        )

        # Pre-unlock lid tracking BEFORE setting unlocked_ever
        unlocked_ever_before = self.unlocked_ever.clone()
        self.pre_unlock_max_lid = torch.where(
            ~unlocked_ever_before, torch.maximum(self.pre_unlock_max_lid, lid_deg), self.pre_unlock_max_lid
        )
        unlocked_now = bolt_mm > 8.0
        unlocked_event = unlocked_now & (~unlocked_ever_before)
        self.unlocked_ever = unlocked_ever_before | unlocked_now

        open_ok = self.unlocked_ever & (lid_deg >= 60.0) & (self.pre_unlock_max_lid < 3.0)
        self.open_hold_steps = torch.where(open_ok, self.open_hold_steps + 1, torch.zeros_like(self.open_hold_steps))

        # V2.2: Stage 2 lid-lip guidance + crack milestone (+8) + pen>2.0mm early stop (keep >0.8mm reward gate)
        lid_crack_now = self.unlocked_ever & (lid_deg > 3.0) & (self.pre_unlock_max_lid < 3.0)
        lid_crack_event = lid_crack_now & (~self.lid_cracked)
        self.lid_cracked = self.lid_cracked | lid_crack_now

        rew_s1 = (
            12.0 * (self.prev_dist_bolt - dist_bolt)
            + 0.10 * torch.exp(-dist_bolt / 0.03)
            + 0.80 * (bolt_mm - self.prev_bolt)
            + 15.0 * unlocked_event.float()
        )
        rew_s2 = (
            10.0 * (self.prev_dist_lid - dist_lid) * (lid_deg < 10.0).float()
            + 0.20 * torch.exp(-dist_lid / 0.03) * (lid_deg < 10.0).float()
            + 0.50 * (lid_deg - self.prev_lid)
            + 8.0 * lid_crack_event.float()
            + 1.0 * open_ok.float()
        )
        rew_task = torch.where(unlocked_ever_before, rew_s2, rew_s1)
        phys_step_ok = (step_pen <= 0.8) & (step_self <= 1.0)
        rew = torch.where(phys_step_ok, rew_task, torch.clamp(rew_task, max=0.0))

        # Action & smoothness regularization
        act_diff = act_clipped - self.prev_act
        q_can_h = self.q_view[:, self.action_indices] * self.signs
        posture_pen = 0.18 * (q_can_h[:, 3:6] ** 2).sum(dim=-1) + 0.025 * (q_can_h[:, 6:] ** 2).sum(dim=-1)
        rew = rew - 0.01 * (act_clipped * act_clipped).sum(dim=-1) - 0.05 * (act_diff * act_diff).sum(dim=-1) - posture_pen
        self.prev_act = act_clipped

        # Smooth warning penalty (0.4-1.5mm pen, 0.3-1.0N self) + hard early-stop at pen > 2.0mm
        pen_pen = 1.0 * torch.clamp(step_pen - 0.4, min=0.0, max=1.5)
        self_pen = 0.5 * torch.clamp(step_self - 0.3, min=0.0, max=2.0)
        rew = rew - pen_pen - self_pen

        # Task & strict physical acceptance
        task_success = open_ok & (self.open_hold_steps >= 15)
        pen_fail = step_pen > 2.0
        phys_ok = finite & (self.ep_max_pen_mm <= 0.8) & (self.ep_max_self_n <= 1.0)
        phys_pass = task_success & phys_ok

        # Only reward clean physical success; early-stop severe penetration with -8
        rew = torch.where(phys_pass, rew + 40.0, rew)
        rew = torch.where(pen_fail, rew - 8.0, rew)
        rew = torch.where(finite, rew, torch.full_like(rew, -20.0))

        terminated = task_success | pen_fail | (~finite)
        truncated = (self.step_count >= self.max_steps) & (~terminated)
        done = terminated | truncated

        self.prev_bolt = bolt_mm
        self.prev_lid = lid_deg
        self.prev_dist_bolt = dist_bolt
        self.prev_dist_lid = dist_lid
        self.ep_ret += rew
        self.ep_max_bolt = torch.maximum(self.ep_max_bolt, bolt_mm)
        self.ep_max_lid = torch.maximum(self.ep_max_lid, lid_deg)

        terminal_obs = self.get_obs()

        extras = {}
        self.last_done_q = self.q_view.clone()
        if done.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            extras["done_count"] = int(done_ids.numel())
            extras["ep_ret"] = self.ep_ret[done_ids].clone()
            extras["ep_success"] = task_success[done_ids].float().clone()
            extras["ep_phys_pass"] = phys_pass[done_ids].float().clone()
            extras["ep_unlocked"] = self.unlocked_ever[done_ids].float().clone()
            extras["ep_max_bolt"] = self.ep_max_bolt[done_ids].clone()
            extras["ep_max_lid"] = self.ep_max_lid[done_ids].clone()
            extras["ep_max_pen_mm"] = self.ep_max_pen_mm[done_ids].clone()
            extras["ep_max_self_n"] = self.ep_max_self_n[done_ids].clone()
            extras["ep_nonfinite"] = (~finite[done_ids]).float().clone()
            self.reset_idx(done_ids)

        obs = self.get_obs()
        extras["terminal_obs"] = terminal_obs
        return obs, rew, terminated, truncated, extras

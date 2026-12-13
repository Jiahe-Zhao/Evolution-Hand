"""Unified All-GPU Batched Mineral v3 Environment for 5 Diverse Dexterous Manipulation Scenes:
  1. pebble07 (ax50-07 浅盘捏石): Pinch-grasp pebble and lift +45mm without disturbing neighbors
  2. stack09  (ax50-09 石料堆放): Pick upper block and stack cleanly on lower block
  3. handle13 (ax50-13 活动提梁): Grasp hinged bail handle and lift container +45mm
  4. keys17   (ax50-17 多指按键): Depress all 4 spring-loaded keys >= 2.8mm
  5. clip22   (ax50-22 夹具按压): Squeeze both ear clips >= 2.0mm and lift plug +25mm

All scenes share Mineral v3 Implicit PD + CUDA Graph + 32D zero-copy GPU tactile + per-substep penetration/self-contact audit.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "/home/zjh/ax50_hand_vnext_20261205")
sys.path.insert(0, "/home/zjh/mineral_v3_rl_latch16")

# MUST import PrototypeHand (calls bootstrap()) before newton/warp
from ax50_hand_vnext.prototype import PrototypeHand, DISTAL_FINGERS
import newton
import newton.solvers
import warp as wp
from env_gpu_v2 import zero_step_buffers_kernel, tactile_and_audit_substep_kernel
from p0_mjcf_patch import apply_p0_builder_excludes, apply_p0_mjw_physics

ROOT = Path("/home/zjh/ax50_hand_vnext_20261205")
TABLETOP_QUAT = np.array([0.44514418624689656, 0.705903984856238, -0.5449858748045009, -0.08084932824857297], dtype=np.float64)
TABLETOP_BASE_POS = np.array([-0.055482547772499204, -0.06922770923208367, 0.16216702990602735], dtype=np.float64)
TABLETOP_REF_OBJ = np.array([-0.093, 0.003, 0.0314], dtype=np.float64)
BASE_MOUNT = TABLETOP_BASE_POS

SCENE_CONFIGS = {
    "pebble07": dict(
        title="07 浅盘捏石",
        xml=str(ROOT / "outputs/nov20/ax50_pebble07/object.xml"),
        init_tip=np.array([-0.093, 0.003, 0.082], dtype=np.float64),
        max_steps=160,
        key_bodies=["item", "neighbor1", "neighbor2"],
        key_joints=[],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "stack09": dict(
        title="09 石料堆放",
        xml=str(ROOT / "outputs/ax50_scene_objects/09.xml"),
        init_tip=np.array([-0.093, 0.003, 0.082], dtype=np.float64),
        max_steps=200,
        key_bodies=["upper", "lower"],
        key_joints=[],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "handle13": dict(
        title="13 活动提梁",
        xml=str(ROOT / "outputs/nov20/ax50_handle13/object.xml"),
        init_tip=np.array([-0.176, -0.022, 0.110], dtype=np.float64),
        max_steps=180,
        key_bodies=["item", "bail"],
        key_joints=["hinge"],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "keys17": dict(
        title="17 多指按键",
        xml="/home/zjh/mineral_v3_rl_multi5/keys17_object.xml",
        init_tip=np.array([-0.123, 0.001, 0.145], dtype=np.float64),
        max_steps=180,
        key_bodies=["key0", "key1", "key2", "key3"],
        key_joints=["slide0", "slide1", "slide2", "slide3"],
        default_ke=2.0,
        default_kd=0.08,
    ),
    "clip22": dict(
        title="22 夹具按压",
        xml=str(ROOT / "outputs/ax50_scene_objects/22.xml"),
        init_tip=np.array([-0.099, 0.019, 0.120], dtype=np.float64),
        max_steps=180,
        key_bodies=["plug", "ear0", "ear1"],
        key_joints=["travel0", "travel1"],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "leaf04": dict(
        title="04 翻页掀叶",
        xml=str(ROOT / "outputs/nov20/ax50_leaf04/leaf_clean.xml"),
        init_tip=np.array([-0.067, 0.010, 0.155], dtype=np.float64),
        max_steps=160,
        key_bodies=["leaf0", "leaf1"],
        key_joints=["hinge0", "hinge1"],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "nut15": dict(
        title="15 拧螺母",
        xml=str(ROOT / "outputs/ax50_scene_objects/15.xml"),
        init_tip=np.array([-0.080, -0.009, 0.145], dtype=np.float64),
        max_steps=180,
        key_bodies=["nut", "guide"],
        key_joints=["turn", "feed"],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "card19": dict(
        title="19 抽牌滑牌",
        xml=str(ROOT / "outputs/ax50_scene_objects/19.xml"),
        init_tip=np.array([-0.123, 0.021, 0.145], dtype=np.float64),
        max_steps=160,
        key_bodies=["card5", "card4", "card1"],
        key_joints=[],
        default_ke=0.0,
        default_kd=0.0,
    ),
    "fruit02": dict(
        title="02 摘果",
        xml=str(ROOT / "outputs/nov20/ax50_fruit02/fruit_clean.xml"),
        init_tip=np.array([-0.093, 0.003, 0.175], dtype=np.float64),
        max_steps=160,
        key_bodies=["fruit"],
        key_joints=[],
        default_ke=0.0,
        default_kd=0.0,
    ),
}


def _add_scene_to_builder(b, cfg, meta):
    b.default_joint_cfg.target_ke = float(cfg["default_ke"])
    b.default_joint_cfg.target_kd = float(cfg["default_kd"])
    from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
    if isinstance(b._shape_collision_filter_pairs, list):
        prev = list(b._shape_collision_filter_pairs)
        restored = _BuilderShapeCollisionFilterPairs()
        for pair in prev:
            restored.append(pair)
        b._shape_collision_filter_pairs = restored
    b.add_mjcf(cfg["xml"], collapse_fixed_joints=False)

    labels = [str(x).rsplit("/", 1)[-1] for x in b.body_label]
    joints = [str(x).rsplit("/", 1)[-1] for x in b.joint_label]
    meta["body_ids"] = {}
    for bn in cfg["key_bodies"]:
        meta["body_ids"][bn] = next(i for i, n in enumerate(labels) if n == bn or n.endswith("_" + bn))
    meta["joint_q"] = {}
    for jn in cfg["key_joints"]:
        ji = next(i for i, n in enumerate(joints) if n == jn or n.endswith(jn))
        meta["joint_q"][jn] = int(b.joint_q_start[ji])
        dof = int(b.joint_qd_start[ji])
        if cfg["default_ke"] == 0.0:
            b.joint_target_ke[dof] = 0.0
            b.joint_target_kd[dof] = 0.0
            b.joint_target_mode[dof] = newton.JointTargetMode.NONE


def _build_template(scene_name, side="left", position=None, device="cuda:0"):
    cfg = SCENE_CONFIGS[scene_name]
    quat = (R.from_euler("z", np.pi/2) * R.from_quat(TABLETOP_QUAT)).as_quat() if scene_name == "clip22" else TABLETOP_QUAT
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
            scene_builder=lambda b: _add_scene_to_builder(b, cfg, meta),
        )
    except RuntimeError as e:
        if "CAPTURED_BUILDER" not in str(e):
            raise
    finally:
        newton.ModelBuilder.finalize = orig_finalize

    b = captured["builder"]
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



@wp.kernel
def fruit_stem_tether_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
    attached: wp.array(dtype=float),
    anchor: wp.vec3,
    body_stride: int,
    fruit_bid: int,
):
    wid = wp.tid()
    idx = wid * body_stride + fruit_bid
    tf = body_q[idx]
    pos = wp.transform_get_translation(tf)
    vel = wp.spatial_top(body_qd[idx])
    fx = float(0.0)
    fy = float(0.0)
    fz = float(-0.11772)  # 12g * 9.81 m/s^2 gravity on berry
    if attached[wid] > 0.5:
        delta = anchor - pos
        dist = wp.length(delta)
        f_stem = 80.0 * delta - 0.30 * vel
        fnorm = wp.length(f_stem)
        if fnorm >= 0.45 or dist >= 0.012:
            attached[wid] = 0.0
        else:
            fx = fx + f_stem[0]
            fy = fy + f_stem[1]
            fz = fz + f_stem[2]
    body_f[idx] = wp.spatial_vector(fx, fy, fz, 0.0, 0.0, 0.0)

class MineralV3Multi5GPUEnv:
    def __init__(
        self,
        scene_name: str,
        num_envs: int = 1024,
        side: str = "left",
        device: str = "cuda:0",
        sim_dt: float = 0.001,
        substeps: int = 20,
        iterations: int = 10,
        nconmax: int = 768,
        njmax: int = 1024,
        rand_xyz_m: float = 0.010,
        rand_rot_rad: float = 0.025,
        rand_finger_rad: float = 0.03,
        seed: int = 0,
        p0_physics: bool = True,
        pen_coef: float = 0.0,
    ):
        assert scene_name in SCENE_CONFIGS, f"Unknown scene {scene_name}"
        self.scene_name = scene_name
        self.cfg = SCENE_CONFIGS[scene_name]
        self.num_envs = int(num_envs)
        self.side = side
        self.device = device
        self.torch_device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.substeps = int(substeps)
        self.max_steps = int(self.cfg["max_steps"])
        self.rand_xyz_m = float(rand_xyz_m)
        self.rand_rot_rad = float(rand_rot_rad)
        self.rand_finger_rad = float(rand_finger_rad)
        self.p0_physics = bool(p0_physics)
        self.pen_coef = float(pen_coef)

        torch.manual_seed(seed)
        wp.init()

        # Pass 1: align Mineral v3 index fingertip (link_2_3) to scene init_tip
        b_tmp, _, _ = _build_template(scene_name, side=side, position=BASE_MOUNT, device=device)
        m_tmp = b_tmp.finalize(device=device)
        s_tmp = m_tmp.state()
        newton.eval_fk(m_tmp, m_tmp.joint_q, m_tmp.joint_qd, s_tmp)
        bnames = [str(n).rsplit("/", 1)[-1] for n in m_tmp.body_label]
        idx_tip = bnames.index("link_2_3")
        tip0 = s_tmp.body_q.numpy()[idx_tip, :3].astype(np.float64)
        mount_pos = BASE_MOUNT + (self.cfg["init_tip"] - tip0)
        del m_tmp, s_tmp, b_tmp

        # Pass 2: build aligned template and replicate N worlds
        single_b, h_meta, meta = _build_template(scene_name, side=side, position=mount_pos, device=device)
        if self.p0_physics:
            apply_p0_builder_excludes(single_b)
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
        self.hand_body_count = int(h_meta.hand_body_count)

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

        # Action step scales (per 20ms control step)
        act_scale = np.full(self.act_dim, 0.06, dtype=np.float32)
        act_scale[0:3] = 0.008
        act_scale[3:6] = 0.025
        self.act_scale = torch.tensor(act_scale, dtype=torch.float32, device=self.torch_device)

        # Body & joint indices
        self.body_names_single = [str(n).rsplit("/", 1)[-1] for n in self.model.body_label[: self.body_stride]]
        tip_names = ["link_1_2", "link_2_3", "link_3_3", "link_4_3", "link_5_3"]
        self.tip_body_ids = torch.tensor([self.body_names_single.index(n) for n in tip_names], dtype=torch.long, device=self.torch_device)
        self.thumb_tip = self.body_names_single.index("link_1_2")
        self.idx_tip = self.body_names_single.index("link_2_3")
        self.mid_tip = self.body_names_single.index("link_3_3")
        self.ring_tip = self.body_names_single.index("link_4_3")
        self.pinky_tip = self.body_names_single.index("link_5_3")
        self.body_ids = meta["body_ids"]
        self.joint_q = meta["joint_q"]
        self.key_body_ids = torch.tensor([self.body_ids[bn] for bn in self.cfg["key_bodies"]], dtype=torch.long, device=self.torch_device)
        self.key_joint_q = [self.joint_q[jn] for jn in self.cfg["key_joints"]]

        # Initial reference tensors
        self.init_q_single = torch.tensor(self.model.joint_q.numpy()[: self.q_stride], dtype=torch.float32, device=self.torch_device)
        self.init_tip = torch.tensor(self.cfg["init_tip"], dtype=torch.float32, device=self.torch_device)

        # SolverMuJoCo (Implicit PD + separate_worlds)
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            solver="newton",
            integrator="implicitfast",
            iterations=(20 if self.p0_physics and iterations == 10 else iterations),
            ls_iterations=(30 if self.p0_physics else 20),
            impratio=(5.0 if self.p0_physics else 1.0),
            nconmax=nconmax,
            njmax=njmax,
            separate_worlds=True,
            use_mujoco_cpu=False,
        )
        if self.p0_physics:
            apply_p0_mjw_physics(self.solver, self.hand_dof_count)

        # Tactile + Audit buffers (identical to V2.2)
        mjm = self.solver.mj_model
        nb = int(mjm.nbody)
        is_hand = np.zeros(nb, dtype=np.int32)
        tactile_slot = np.full(nb, -1, dtype=np.int32)
        slot_map = {"palm": 0, "link_1_2": 1, "link_2_2": 2, "link_2_3": 3, "link_3_3": 4, "link_4_3": 5, "link_5_3": 6, "link_1_1": 7}
        for bi in range(nb):
            bname = mjm.body(bi).name.rsplit("/", 1)[-1]
            # Check if body is part of hand
            if any(bname.endswith(s) for s in self.body_names_single[: self.hand_body_count]):
                is_hand[bi] = 1
                for k, sl in slot_map.items():
                    if bname == k or bname.endswith("_" + k):
                        tactile_slot[bi] = sl
                        break

        self.body_is_hand_wp = wp.array(is_hand, dtype=int, device=device)
        self.body_tactile_slot_wp = wp.array(tactile_slot, dtype=int, device=device)
        self.tactile_sum_wp = wp.zeros((self.num_envs, 8), dtype=wp.vec3, device=device)
        self.tactile_load_wp = wp.zeros((self.num_envs, 8), dtype=float, device=device)
        self.step_max_pen_wp = wp.zeros(self.num_envs, dtype=float, device=device)
        self.step_max_self_wp = wp.zeros(self.num_envs, dtype=float, device=device)

        self.tactile_sum_t = wp.to_torch(self.tactile_sum_wp)
        self.tactile_load_t = wp.to_torch(self.tactile_load_wp)
        self.step_max_pen_t = wp.to_torch(self.step_max_pen_wp)
        self.step_max_self_t = wp.to_torch(self.step_max_self_wp)

        self.q_view = wp.to_torch(self.state.joint_q).view(self.num_envs, self.q_stride)
        self.qd_view = wp.to_torch(self.state.joint_qd).view(self.num_envs, self.dof_stride)
        self.bq_view = wp.to_torch(self.state.body_q).view(self.num_envs, self.body_stride, 7)
        self.target_view = wp.to_torch(self.control.joint_target_q).view(self.num_envs, self.q_stride)

        # Save initial object body positions (per world)
        self.init_key_pos = self.bq_view[0, self.key_body_ids, :3].clone()  # (K, 3)

        # Physical breakable stem + gravity for fruit02 (matches official fruit_runtime.py 0.45N break)
        self.fruit_attached_wp = wp.ones(self.num_envs, dtype=float, device=device)
        self.fruit_attached_t = wp.to_torch(self.fruit_attached_wp)
        self.fruit_anchor_vec = wp.vec3(
            float(self.init_key_pos[0, 0].item()),
            float(self.init_key_pos[0, 1].item()),
            float(self.init_key_pos[0, 2].item()),
        ) if self.scene_name == "fruit02" else wp.vec3(0.0, 0.0, 0.0)

        # Capture CUDA Graph for substeps
        mjd = self.solver.mjw_data
        mjm_w = self.solver.mjw_model
        max_con = int(mjd.contact.worldid.shape[0])

        with wp.ScopedCapture() as cap:
            wp.launch(
                zero_step_buffers_kernel, dim=self.num_envs,
                inputs=[self.tactile_sum_wp, self.tactile_load_wp, self.step_max_pen_wp, self.step_max_self_wp],
                device=device,
            )
            for s in range(self.substeps):
                src_s = self.state if (s % 2 == 0) else self.nxt
                dst_s = self.nxt if (s % 2 == 0) else self.state
                if self.scene_name == "fruit02":
                    wp.launch(
                        fruit_stem_tether_kernel, dim=self.num_envs,
                        inputs=[
                            src_s.body_q, src_s.body_qd, src_s.body_f,
                            self.fruit_attached_wp, self.fruit_anchor_vec,
                            self.body_stride, int(self.body_ids["fruit"]),
                        ],
                        device=device,
                    )
                self.solver.step(src_s, dst_s, self.control, None, self.sim_dt)
                wp.launch(
                    tactile_and_audit_substep_kernel, dim=max_con,
                    inputs=[
                        mjd.nacon, mjd.contact.worldid, mjd.contact.geom, mjd.contact.dist,
                        mjd.contact.dim, mjd.contact.frame, mjd.contact.efc_address,
                        mjd.efc.force, mjm_w.geom_bodyid, self.body_is_hand_wp,
                        self.body_tactile_slot_wp, self.tactile_sum_wp, self.tactile_load_wp,
                        self.step_max_pen_wp, self.step_max_self_wp,
                    ],
                    device=device,
                )
        self.step_graph = cap.graph

        # Episode state buffers
        self.step_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.torch_device)
        self.cur_target_can = torch.zeros((self.num_envs, self.n_all_act), dtype=torch.float32, device=self.torch_device)
        self.prev_act = torch.zeros((self.num_envs, self.act_dim), dtype=torch.float32, device=self.torch_device)
        self.last_tactile_obs = torch.zeros((self.num_envs, 32), dtype=torch.float32, device=self.torch_device)
        self.ep_max_pen_mm = torch.zeros(self.num_envs, dtype=torch.float32, device=self.torch_device)
        self.ep_max_self_n = torch.zeros(self.num_envs, dtype=torch.float32, device=self.torch_device)
        self.prev_metric = torch.zeros(self.num_envs, dtype=torch.float32, device=self.torch_device)
        self.prev_dist = torch.full((self.num_envs,), -1.0, dtype=torch.float32, device=self.torch_device)
        self.hold_counter = torch.zeros(self.num_envs, dtype=torch.int32, device=self.torch_device)
        self.prev_obj_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.torch_device)
        self.has_prev_obj = torch.zeros(self.num_envs, dtype=torch.bool, device=self.torch_device)
        self.last_done_q = None
        self.keys_pressed_ever = torch.zeros((self.num_envs, 4), dtype=torch.bool, device=self.torch_device)

        obs0 = self.reset_all()
        self.obs_dim = int(obs0.shape[1])

    def _apply_canonical_targets(self):
        for pip_i, dip_i in self.pip_pairs:
            self.cur_target_can[:, dip_i] = torch.clamp(
                self.cur_target_can[:, pip_i] * self.pip_dip_ratio,
                self.lo_all[dip_i], self.hi_all[dip_i],
            )
        self.target_view[:, self.action_indices] = self.cur_target_can * self.signs

    def reset_envs(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()
        self.q_view[env_ids] = self.init_q_single.unsqueeze(0).expand(n, -1)
        self.qd_view[env_ids] = 0.0
        wp.to_torch(self.nxt.joint_q).view(self.num_envs, self.q_stride)[env_ids] = self.init_q_single.unsqueeze(0).expand(n, -1)
        wp.to_torch(self.nxt.joint_qd).view(self.num_envs, self.dof_stride)[env_ids] = 0.0

        # Domain randomization on wrist & fingers
        noise = torch.zeros((n, self.n_all_act), dtype=torch.float32, device=self.torch_device)
        noise[:, 0:3] = (torch.rand((n, 3), device=self.torch_device) * 2.0 - 1.0) * self.rand_xyz_m
        noise[:, 3:6] = (torch.rand((n, 3), device=self.torch_device) * 2.0 - 1.0) * self.rand_rot_rad
        noise[:, 6:] = (torch.rand((n, self.n_all_act - 6), device=self.torch_device) * 2.0 - 1.0) * self.rand_finger_rad

        q_can0 = (self.init_q_single[self.action_indices] * self.signs).unsqueeze(0).expand(n, -1)
        q_can_r = torch.clamp(q_can0 + noise, self.lo_all.unsqueeze(0), self.hi_all.unsqueeze(0))
        for pip_i, dip_i in self.pip_pairs:
            q_can_r[:, dip_i] = torch.clamp(q_can_r[:, pip_i] * self.pip_dip_ratio, self.lo_all[dip_i], self.hi_all[dip_i])

        self.q_view[env_ids.unsqueeze(1), self.action_indices.unsqueeze(0)] = q_can_r * self.signs.unsqueeze(0)
        self.cur_target_can[env_ids] = q_can_r
        self._apply_canonical_targets()

        self.step_count[env_ids] = 0
        self.prev_act[env_ids] = 0.0
        self.last_tactile_obs[env_ids] = 0.0
        self.ep_max_pen_mm[env_ids] = 0.0
        self.ep_max_self_n[env_ids] = 0.0
        self.prev_metric[env_ids] = 0.0
        self.prev_dist[env_ids] = -1.0
        self.hold_counter[env_ids] = 0
        self.has_prev_obj[env_ids] = False
        self.keys_pressed_ever[env_ids] = False
        self.fruit_attached_t[env_ids] = 1.0

    def reset_all(self):
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.torch_device)
        self.reset_envs(all_ids)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        return self.get_obs()

    def get_obs(self) -> torch.Tensor:
        q_can = self.q_view[:, self.action_indices] * self.signs
        qd_can = torch.clamp(self.qd_view[:, self.action_indices] * self.signs, -10.0, 10.0) * 0.1
        tips = (self.bq_view[:, self.tip_body_ids, :3] - self.init_tip) * 10.0
        key_pos = self.bq_view[:, self.key_body_ids, :3]  # (N, K, 3)
        ix_pos = self.bq_view[:, self.idx_tip, :3].unsqueeze(1)
        th_pos = self.bq_view[:, self.thumb_tip, :3].unsqueeze(1)

        parts = [
            q_can,
            qd_can,
            tips.reshape(self.num_envs, -1),
            ((key_pos - self.init_tip) * 10.0).reshape(self.num_envs, -1),
            ((key_pos - ix_pos) * 10.0).reshape(self.num_envs, -1),
            ((key_pos - th_pos) * 10.0).reshape(self.num_envs, -1),
            self.cur_target_can[:, self.indep_idx],
            (1.0 - self.step_count.float() / float(self.max_steps)).unsqueeze(-1),
            self.last_tactile_obs,
        ]
        if self.key_joint_q:
            jq = torch.stack([self.q_view[:, q] * 100.0 for q in self.key_joint_q], dim=-1)
            parts.append(jq)
        if self.scene_name == "keys17":
            parts.append(self.keys_pressed_ever.float())
        return torch.clamp(torch.nan_to_num(torch.cat(parts, dim=-1), nan=0.0, posinf=20.0, neginf=-20.0), -20.0, 20.0)

    def _compute_task_reward_and_success(self, step_pen, step_self, act_diff_sq):
        sc = self.scene_name
        th = self.bq_view[:, self.thumb_tip, :3]
        ix = self.bq_view[:, self.idx_tip, :3]
        md = self.bq_view[:, self.mid_tip, :3]
        rg = self.bq_view[:, self.ring_tip, :3]
        pk = self.bq_view[:, self.pinky_tip, :3]
        # Soft gate: full reward <= 0.80mm, 0.3x reward up to 2.0mm so PPO is NOT terrified of touching objects!
        pos_gate = torch.ones_like(step_pen) if self.pen_coef == 0.0 else torch.where(step_pen <= 0.80, torch.ones_like(step_pen), torch.where(step_pen <= 2.00, torch.full_like(step_pen, 0.3), torch.zeros_like(step_pen)))
        # Fingertip tactile load (slots 1..6 = thumb, index, middle, ring, pinky tips)
        tip_load = self.tactile_load_t[:, 1:7].sum(dim=-1) / float(self.substeps)
        has_touch = (tip_load > 0.05).float()
        hand_load = self.tactile_load_t.sum(dim=-1) / float(self.substeps)
        has_hand_touch = (hand_load > 0.01).float()

        def approach_delta(cur_d):
            first = self.prev_dist < 0.0
            delta = torch.where(first, torch.zeros_like(cur_d), self.prev_dist - cur_d)
            self.prev_dist = torch.where(first, cur_d, torch.minimum(self.prev_dist, cur_d))
            return torch.clamp(delta, 0.0, 0.03)

        if sc == "pebble07":
            item = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["item"], :3], 0.0), -2.0, 2.0)
            n1 = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["neighbor1"], :3], 0.0), -2.0, 2.0)
            n2 = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["neighbor2"], :3], 0.0), -2.0, 2.0)
            z0 = self.init_key_pos[0, 2]
            lift_mm = torch.clamp((item[:, 2] - z0) * 1000.0, 0.0, 80.0)
            d_th = torch.norm(th - item, dim=-1)
            d_ix = torch.norm(ix - item, dim=-1)
            d_pinch = 0.5 * (d_th + d_ix)
            ap = approach_delta(d_pinch)
            pinch_touch = ((d_th < 0.030) & (d_ix < 0.030)).float() * (0.4 + 0.8 * has_touch)
            nbr_disp = torch.maximum(
                torch.norm(n1[:, :2] - self.init_key_pos[1, :2], dim=-1),
                torch.norm(n2[:, :2] - self.init_key_pos[2, :2], dim=-1),
            ) * 1000.0
            prog = torch.clamp(lift_mm - self.prev_metric, 0.0, 15.0)
            self.prev_metric = torch.maximum(self.prev_metric, lift_mm)
            rew = pos_gate * (
                40.0 * ap
                + 1.0 * pinch_touch
                + 1.2 * prog
                + 0.12 * lift_mm
            ) - 0.02 * torch.clamp(nbr_disp - 12.0, 0.0, 30.0)
            is_lifted = (lift_mm >= 45.0) & (nbr_disp < 25.0)
            self.hold_counter = torch.where(is_lifted, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 4
            metric = lift_mm

        elif sc == "stack09":
            up = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["upper"], :3], 0.0), -2.0, 2.0)
            lo = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["lower"], :3], 0.0), -2.0, 2.0)
            d_th = torch.norm(th - up, dim=-1)
            d_ix = torch.norm(ix - up, dim=-1)
            d_pinch = 0.5 * (d_th + d_ix)
            ap = approach_delta(d_pinch)
            pinch_touch = ((d_th < 0.032) & (d_ix < 0.032)).float() * (0.4 + 0.8 * has_touch)
            xy_dist_mm = torch.norm(up[:, :2] - lo[:, :2], dim=-1) * 1000.0
            dz_mm = (up[:, 2] - lo[:, 2]) * 1000.0
            lift_mm = torch.clamp((up[:, 2] - self.init_key_pos[0, 2]) * 1000.0, 0.0, 50.0)
            align = torch.exp(-0.05 * xy_dist_mm) * torch.exp(-0.04 * torch.abs(dz_mm - 24.0))
            stage_val = 0.04 * lift_mm + 4.0 * align
            prog = torch.clamp(stage_val - self.prev_metric, 0.0, 2.0)
            self.prev_metric = torch.maximum(self.prev_metric, stage_val)
            rew = pos_gate * (
                40.0 * ap
                + 1.0 * pinch_touch
                + 10.0 * prog
                + 0.08 * lift_mm
                + 2.5 * align
            )
            on_top = (xy_dist_mm < 15.0) & (dz_mm > 15.0) & (dz_mm < 45.0)
            self.hold_counter = torch.where(on_top, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 5
            metric = torch.nan_to_num(align * 100.0, nan=0.0)

        elif sc == "handle13":
            item = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["item"], :3], 0.0), -2.0, 2.0)
            bail = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["bail"], :3], 0.0), -2.0, 2.0)
            obj_speed = torch.where(self.has_prev_obj, torch.norm(item - self.prev_obj_pos, dim=-1) / 0.02, torch.zeros_like(step_pen))
            self.prev_obj_pos = item.clone(); self.has_prev_obj[:] = True
            z0 = self.init_key_pos[0, 2]
            lift_mm = torch.clamp((item[:, 2] - z0) * 1000.0, 0.0, 100.0)
            lift_c = torch.clamp(lift_mm, 0.0, 65.0)
            d_bail = 0.5 * (torch.norm(ix - bail, dim=-1) + torch.norm(md - bail, dim=-1))
            ap = approach_delta(d_bail)
            hook_ok = (d_bail < 0.055) & (has_hand_touch > 0.5)
            stable_lift = (lift_mm >= 38.0) & (lift_mm <= 90.0) & hook_ok & (obj_speed < 0.15)
            prog = torch.clamp(lift_c - self.prev_metric, 0.0, 8.0) * hook_ok.float()
            self.prev_metric = torch.maximum(self.prev_metric, lift_c * hook_ok.float())
            toss_pen = 2.5 * torch.clamp(obj_speed - 0.15, 0.0, 1.5) * (lift_mm > 8.0).float() + 0.05 * torch.clamp(lift_mm - 80.0, 0.0, 60.0)
            q_can_cur = self.q_view[:, self.action_indices] * self.signs
            posture_pen = 0.08 * (q_can_cur[:, 3:6] ** 2).sum(dim=-1) + 0.012 * (q_can_cur[:, 6:] ** 2).sum(dim=-1) + 0.06 * act_diff_sq
            pen_pen = self.pen_coef * (
                1.2 * torch.clamp(step_pen - 0.55, 0.0, 3.0)
                + 0.5 * torch.clamp(self.ep_max_pen_mm - 0.65, 0.0, 3.0)
                + 0.8 * torch.clamp(step_self - 0.40, 0.0, 4.0)
            )
            rew = pos_gate * (35.0 * ap + 1.0 * hook_ok.float() + 0.8 * prog + 0.05 * lift_c * hook_ok.float() + 2.2 * stable_lift.float()) - toss_pen - posture_pen - pen_pen
            self.hold_counter = torch.where(stable_lift, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 20
            metric = lift_mm

        elif sc == "keys17":
            k_mm = torch.stack([self.q_view[:, self.joint_q[f"slide{i}"]] * 1000.0 for i in range(4)], dim=-1)
            newly_pressed = (k_mm >= 2.8) & (~self.keys_pressed_ever)
            self.keys_pressed_ever = self.keys_pressed_ever | (k_mm >= 2.8)
            k_pos = self.bq_view[:, self.key_body_ids, :3]
            f4 = torch.stack([ix, md, rg, pk], dim=1)
            unpressed = (~self.keys_pressed_ever).float()  # (N, 4)
            d_each = torch.norm(f4 - k_pos, dim=-1)  # (N, 4)
            d_unp = (d_each * unpressed).sum(dim=-1) / (unpressed.sum(dim=-1) + 1e-4)
            ap = approach_delta(d_unp)
            unp_k = (k_mm.clamp(0.0, 3.2) * unpressed).sum(dim=-1)
            prog = torch.clamp(unp_k - self.prev_metric, 0.0, 6.0)
            self.prev_metric = torch.where(newly_pressed.any(dim=-1), torch.zeros_like(self.prev_metric), torch.maximum(self.prev_metric, unp_k))
            self.prev_dist = torch.where(newly_pressed.any(dim=-1), torch.full_like(self.prev_dist, -1.0), self.prev_dist)
            rew = pos_gate * (
                35.0 * ap
                + 3.0 * prog
                + 20.0 * newly_pressed.float().sum(dim=-1)
            )
            success = self.keys_pressed_ever.all(dim=-1)
            metric = self.keys_pressed_ever.float().sum(dim=-1) * 25.0

        elif sc == "leaf04":
            l0 = self.bq_view[:, self.body_ids["leaf0"], :3]
            l1 = self.bq_view[:, self.body_ids["leaf1"], :3]
            h0 = torch.clamp(self.q_view[:, self.joint_q["hinge0"]], 0.0, 1.58) * 57.29578
            h1 = torch.clamp(self.q_view[:, self.joint_q["hinge1"]], 0.0, 1.58) * 57.29578
            ang_mean = 0.5 * (h0 + h1)
            d_ap = 0.5 * (torch.norm(ix - l0, dim=-1) + torch.norm(md - l1, dim=-1))
            ap = approach_delta(d_ap)
            prog = torch.clamp(ang_mean - self.prev_metric, 0.0, 15.0)
            self.prev_metric = torch.maximum(self.prev_metric, ang_mean)
            rew = pos_gate * (35.0 * ap + 0.6 * prog + 0.04 * ang_mean)
            done_ang = (h0 >= 40.0) & (h1 >= 40.0)
            self.hold_counter = torch.where(done_ang, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 3
            metric = ang_mean

        elif sc == "nut15":
            nut = self.bq_view[:, self.body_ids["nut"], :3]
            # Unidirectional positive threading (feed advances along +turn per screw_lead equality)
            turn_deg = torch.clamp(self.q_view[:, self.joint_q["turn"]] * 57.29578, 0.0, 360.0)
            d_ap = 0.5 * (torch.norm(th - nut, dim=-1) + torch.norm(ix - nut, dim=-1))
            ap = approach_delta(d_ap)
            touch = ((d_ap < 0.035).float()) * (0.3 + 0.7 * has_touch)
            prog = torch.clamp(turn_deg - self.prev_metric, 0.0, 25.0)
            self.prev_metric = torch.maximum(self.prev_metric, turn_deg)
            pen_pen = self.pen_coef * (1.0 * torch.clamp(step_pen - 0.65, 0.0, 3.0) + 0.4 * torch.clamp(self.ep_max_pen_mm - 0.75, 0.0, 3.0))
            rew = pos_gate * (35.0 * ap + 0.8 * touch + 0.6 * prog + 0.03 * turn_deg) - pen_pen
            done_turn = turn_deg >= 90.0
            self.hold_counter = torch.where(done_turn, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 2
            metric = turn_deg

        elif sc == "fruit02":
            fr = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["fruit"], :3], 0.0), -2.0, 2.0)
            obj_speed = torch.where(self.has_prev_obj, torch.norm(fr - self.prev_obj_pos, dim=-1) / 0.02, torch.zeros_like(step_pen))
            self.prev_obj_pos = fr.clone(); self.has_prev_obj[:] = True
            z0 = self.init_key_pos[0, 2]
            lift_mm = torch.clamp((fr[:, 2] - z0) * 1000.0, 0.0, 150.0)
            lift_c = torch.clamp(lift_mm, 0.0, 50.0)
            v_th = th - fr
            v_ix = ix - fr
            d_th = torch.norm(v_th, dim=-1)
            d_ix = torch.norm(v_ix, dim=-1)
            d_md = torch.norm(md - fr, dim=-1)
            opp_cos = (v_th * v_ix).sum(dim=-1) / (d_th * d_ix + 1e-6)
            d_ap = 0.5 * (d_th + d_ix)
            ap = approach_delta(d_ap)
            # True opposing pinch: thumb & index on opposite sides of fruit + hand contact
            opp_bonus = torch.clamp(-opp_cos, 0.0, 1.0) * ((d_th < 0.045) & (d_ix < 0.045)).float()
            enclose = (d_th < 0.042) & (d_ix < 0.042) & (opp_cos < 0.2) & (has_hand_touch > 0.5)
            detached = (self.fruit_attached_t < 0.5)
            stable_lift = detached & (lift_mm >= 20.0) & (lift_mm <= 65.0) & enclose & (obj_speed < 0.12)
            # STRICTLY ZERO lift progress unless enclosed in opposing pinch!
            prog = torch.clamp(lift_c - self.prev_metric, 0.0, 6.0) * enclose.float()
            self.prev_metric = torch.maximum(self.prev_metric, lift_c * enclose.float())
            toss_pen = 3.0 * torch.clamp(obj_speed - 0.12, 0.0, 1.5) * (lift_mm > 5.0).float() + 0.08 * torch.clamp(lift_mm - 65.0, 0.0, 100.0)
            q_can_cur = self.q_view[:, self.action_indices] * self.signs
            posture_pen = 0.08 * (q_can_cur[:, 3:6] ** 2).sum(dim=-1) + 0.012 * (q_can_cur[:, 6:] ** 2).sum(dim=-1) + 0.06 * act_diff_sq
            pen_pen = self.pen_coef * (
                1.0 * torch.clamp(step_pen - 0.60, 0.0, 3.0)
                + 0.4 * torch.clamp(self.ep_max_pen_mm - 0.70, 0.0, 3.0)
                + 0.6 * torch.clamp(step_self - 0.40, 0.0, 4.0)
            )
            rew = pos_gate * (40.0 * ap + 1.2 * opp_bonus + 1.5 * enclose.float() + 1.0 * prog + 0.06 * lift_c * enclose.float() + 2.5 * stable_lift.float()) - toss_pen - posture_pen - pen_pen
            self.hold_counter = torch.where(stable_lift, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 20
            metric = lift_mm

        elif sc == "card19":
            c5 = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["card5"], :3], 0.0), -2.0, 2.0)
            c1 = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["card1"], :3], 0.0), -2.0, 2.0)
            disp_mm = torch.norm(c5[:, :2] - self.init_key_pos[0, :2], dim=-1) * 1000.0
            base_mm = torch.norm(c1[:, :2] - self.init_key_pos[2, :2], dim=-1) * 1000.0
            d_ap = 0.5 * (torch.norm(ix - c5, dim=-1) + torch.norm(md - c5, dim=-1))
            ap = approach_delta(d_ap)
            touch = ((d_ap < 0.032).float()) * (0.3 + 0.7 * has_touch)
            prog = torch.clamp(disp_mm - self.prev_metric, 0.0, 10.0)
            self.prev_metric = torch.maximum(self.prev_metric, disp_mm)
            rew = pos_gate * (35.0 * ap + 0.6 * touch + 0.8 * prog + 0.05 * disp_mm) - 0.04 * torch.clamp(base_mm - 8.0, 0.0, 30.0)
            done_slide = (disp_mm >= 35.0) & (base_mm < 15.0)
            self.hold_counter = torch.where(done_slide, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 3
            metric = disp_mm

        elif sc == "clip22":
            plug = torch.clamp(torch.nan_to_num(self.bq_view[:, self.body_ids["plug"], :3], 0.0), -2.0, 2.0)
            e0 = self.q_view[:, self.joint_q["travel0"]] * 1000.0
            e1 = self.q_view[:, self.joint_q["travel1"]] * 1000.0
            z0 = self.init_key_pos[0, 2]
            lift_mm = torch.clamp((plug[:, 2] - z0) * 1000.0, 0.0, 60.0)
            d_th = torch.norm(th - plug, dim=-1)
            d_ix = torch.norm(ix - plug, dim=-1)
            d_pinch = 0.5 * (d_th + d_ix)
            ap = approach_delta(d_pinch)
            pinch_touch = ((d_th < 0.035) & (d_ix < 0.035)).float() * (0.4 + 0.8 * has_touch)
            sum_e = (e0.clamp(0.0, 3.8) + e1.clamp(0.0, 3.8))
            squeeze = torch.minimum(e0, e1).clamp(0.0, 3.8)
            stage_val = 4.0 * sum_e + 6.0 * squeeze + lift_mm
            prog = torch.clamp(stage_val - self.prev_metric, 0.0, 15.0)
            self.prev_metric = torch.maximum(self.prev_metric, stage_val)
            rew = pos_gate * (
                40.0 * ap
                + 1.0 * pinch_touch
                + 0.8 * sum_e
                + 1.2 * squeeze
                + 1.0 * prog
                + 0.10 * lift_mm
            )
            is_done = (e0 >= 2.0) & (e1 >= 2.0) & (lift_mm >= 25.0)
            self.hold_counter = torch.where(is_done, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
            success = self.hold_counter >= 3
            metric = lift_mm

        # Gentle penetration penalty so PPO explores contact first, then refines <0.80mm for +40 PASS bonus
        pen_cost = 0.5 * torch.clamp(step_pen - 0.80, min=0.0, max=4.0)
        self_cost = 0.5 * torch.clamp(step_self - 0.80, min=0.0, max=5.0)
        smooth_cost = 0.01 * act_diff_sq
        rew = rew - pen_cost - self_cost - smooth_cost - 0.02

        phys_pass = success & (self.ep_max_pen_mm < 0.80) & (self.ep_max_self_n < 1.00)
        rew = rew + 40.0 * success.float() + 50.0 * phys_pass.float()
        rew = torch.clamp(torch.nan_to_num(rew, nan=-5.0, posinf=120.0, neginf=-30.0), -30.0, 120.0)
        return rew, success, phys_pass, metric

    def step(self, raw_act: torch.Tensor):
        act_clipped = torch.clamp(raw_act, -1.0, 1.0)
        act_diff_sq = (act_clipped - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act_clipped.clone()

        q_can = self.q_view[:, self.action_indices] * self.signs
        indep_target = q_can[:, self.indep_idx] + act_clipped * self.act_scale
        self.cur_target_can[:, self.indep_idx] = torch.clamp(
            indep_target, self.lo_all[self.indep_idx], self.hi_all[self.indep_idx]
        )
        self._apply_canonical_targets()

        wp.capture_launch(self.step_graph)
        self.step_count += 1

        inv_sub = 1.0 / float(self.substeps)
        tac_f = self.tactile_sum_t * inv_sub
        tac_l = (self.tactile_load_t * inv_sub).unsqueeze(-1)
        self.last_tactile_obs = torch.clamp(torch.cat([tac_f, tac_l], dim=-1).reshape(self.num_envs, -1) * 0.2, -5.0, 5.0)

        step_pen = self.step_max_pen_t
        step_self = self.step_max_self_t
        self.ep_max_pen_mm = torch.maximum(self.ep_max_pen_mm, step_pen)
        self.ep_max_self_n = torch.maximum(self.ep_max_self_n, step_self)

        rew, success, phys_pass, metric = self._compute_task_reward_and_success(step_pen, step_self, act_diff_sq)

        bad_phys = (~torch.isfinite(self.q_view).all(dim=-1)) | (~torch.isfinite(self.bq_view.reshape(self.num_envs, -1)).all(dim=-1))
        severe_pen = (step_pen > 8.00) | bad_phys
        rew = rew - 3.0 * severe_pen.float()
        terminated = success | severe_pen
        truncated = (self.step_count >= self.max_steps) & (~terminated)
        done = terminated | truncated

        extras = {}
        self.last_done_q = self.q_view.clone()
        if done.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            extras["ep_success"] = success[done_ids].float().clone()
            extras["ep_phys_pass"] = phys_pass[done_ids].float().clone()
            extras["ep_max_pen_mm"] = self.ep_max_pen_mm[done_ids].clone()
            extras["ep_max_self_n"] = self.ep_max_self_n[done_ids].clone()
            extras["ep_metric"] = metric[done_ids].clone()
            extras["ep_len"] = self.step_count[done_ids].float().clone()
            self.reset_envs(done_ids)
            newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

        return self.get_obs(), rew, terminated, truncated, extras


if __name__ == "__main__":
    import time
    for sc in SCENE_CONFIGS:
        t0 = time.perf_counter()
        env = MineralV3Multi5GPUEnv(sc, num_envs=32, seed=42)
        for _ in range(10):
            act = torch.randn((32, env.act_dim), device="cuda:0") * 0.2
            obs, rew, term, trunc, ex = env.step(act)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        print(f"[SMOKE OK] {sc:10s} ({SCENE_CONFIGS[sc]['title']}) | obs={env.obs_dim} act={env.act_dim} | rew={rew.mean():.3f} pen={env.ep_max_pen_mm.mean():.2f}mm | t={time.perf_counter()-t0:.1f}s", flush=True)
        del env
        torch.cuda.empty_cache()

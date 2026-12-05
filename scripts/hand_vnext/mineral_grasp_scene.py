"""Mineral v3 prototype hand + the accepted 50 g pebble transfer scene.

Shared helpers for the functional grasp validation scripts.  The physics model
is the independent ``PrototypeHand`` (mineral_v3 collision surface, anthro_v1
finger profile, four MCP lateral axes, PIP->DIP coordination, self-contact
tactile) with the same pebble XML used by the rigid transfer baseline.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from portable_runtime import bootstrap  # noqa: E402

bootstrap()
sys.path.insert(0, str(ROOT / "scripts/nov20/ax50_pebble07"))
sys.path.insert(0, str(ROOT / "scripts/rigid_pebble"))

import newton  # noqa: E402
import mujoco
from scipy.spatial.transform import Rotation  # noqa: E402

import warp as wp  # noqa: E402

from ax50_hand_vnext.prototype import PrototypeHand  # noqa: E402
from common import (  # noqa: E402
    A,
    S,
    SHIFT,
    collect,
    initialize,
    instrument,
    native_fk,
)
from hold_safety import DepthGuard, StoneClearance  # noqa: E402
from pebble_runtime import PebbleRuntime  # noqa: E402

ASSETS = ROOT / "assets/rigid_pebble_1130"
OUT = ROOT / "outputs/hand_vnext_20261205/mineral_v3_grasp"
OBJECT_LEFT = ASSETS / "object_transfer_50g.xml"
OBJECT_RIGHT = ASSETS / "object_transfer_50g_right.xml"
DT = 0.00025
CONTROL_DT = 0.01
PENETRATION_GATE_MM = 0.8
SELF_FORCE_GATE_N = 1.0
HAND_ENV_FORCE_GATE_N = 1.0


class PebblePrototypeHand(PrototypeHand):
    """Prototype hand whose builder also imports the pebble MJCF."""

    _add_brush = PebbleRuntime._add_brush

    def __init__(self, *args, object_xml=None, **kwargs):
        self.object_xml = Path(object_xml)
        super().__init__(*args, **kwargs)


def hand_pose(side):
    candidate = json.loads((ASSETS / "candidate.json").read_text())
    position = np.array(candidate["position"], dtype=float) + [0.0, 0.0, 0.05]
    rotation = Rotation.from_quat(candidate["orientation"]).as_matrix()
    if side == "right":
        position = S @ position + SHIFT
        rotation = S @ rotation @ A
    return position, Rotation.from_matrix(rotation).as_quat()


def build_hand(side, device="cpu", iterations=40):
    position, orientation = hand_pose(side)
    xml = OBJECT_LEFT if side == "left" else OBJECT_RIGHT
    hand = PebblePrototypeHand(
        side=side,
        device=device,
        wrist="six_axis",
        position=position,
        orientation=orientation,
        gravity=(0, 0, -9.81),
        object_xml=str(xml),
        mcp_lateral=True,
        coordination="pip_dip",
        finger_profile="anthro_v1",
        collision_surface="mineral_v3",
        self_contact_tactile=True,
        iterations=iterations,
    )
    return hand, xml


def apply_transfer_physics(hand, mu=0.9, solver_profile="elliptic100"):
    """Inherit the accepted transfer friction, solver cone and torque caps."""
    values = hand.model.shape_material_mu.numpy()
    values[:] = mu
    hand.model.shape_material_mu.assign(values)
    old_gap = hand.model.shape_gap.numpy().copy()
    hand.model.shape_gap.assign(np.full_like(old_gap, 0.0008))
    hand.rigid = newton.solvers.SolverMuJoCo(
        hand.model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        iterations=40,
        nconmax=4096,
        njmax=8192,
        integrator="implicitfast",
        cone="elliptic",
        impratio=100.0 if solver_profile == "elliptic100" else 10.0,
    )
    hand.rigid.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    hand.contact_detection_audit = dict(midphase_bypass=True, self_collision_unchanged=True, old_gap_m=np.unique(old_gap).tolist(), all_shape_gap_m=0.0008, penetration_gate_mm=0.8)
    hand.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    caps = hand.caps.numpy()
    for k, name in enumerate(hand.action_names):
        if name in (
            "thumb_sweep",
            "arch_1",
            "thumb_axial",
            "digit_1_flex_1",
            "digit_1_flex_2",
        ):
            caps[hand.action_indices[k]] = 0.2
        if name in (
            "arch_2",
            "digit_2_flex_1",
            "digit_2_flex_2",
            "digit_2_flex_3",
        ):
            caps[hand.action_indices[k]] = 0.1
    hand.caps.assign(caps)
    return hand


def instrument_cpu(hand):
    """``common.instrument`` bound to ``hand.device``.

    The baseline helper allocates the impulse accumulators and launches the
    collection kernel on the default device.  This validation runs the hand on
    CPU MuJoCo, so both must follow ``hand.device``; otherwise the kernel reads
    host pointers as device pointers and faults.
    """
    device = hand.device
    hand.stone_impulse = wp.zeros(4, dtype=wp.vec3, device=device)
    hand.stone_normal_impulse = wp.zeros(4, dtype=float, device=device)
    hand.thumb = hand.body_names.index("link_1_2")
    hand.index = hand.body_names.index("link_2_3")
    step = hand.step

    def record_step(dt=DT):
        step(dt)
        c = hand.contacts
        wp.launch(
            collect,
            c.rigid_contact_max,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                hand.model.shape_body,
                c.force,
                c.rigid_contact_normal,
                hand.item,
                hand.thumb,
                hand.index,
                hand.hand_body_count,
                dt,
                hand.stone_impulse,
                hand.stone_normal_impulse,
            ],
            device=device,
        )

    hand.step = record_step
    hand._advance_graph = None
    return hand


def baseline_q0(hand, side):
    """Map the recorded baseline pose onto the prototype joint layout by name.

    ``recorded_rigid_motion.npz`` holds the left baseline native joint vector
    (28 hand joints including ``tissue`` followed by three free bodies).  The
    prototype joint order is the baseline order with ``digit_N_abduct``
    inserted after each arch.  Never assign positionally: resolve names.
    """
    source = np.load(ASSETS / "recorded_rigid_motion.npz")
    recorded_q = source["initial_q"]
    base_names = [n for n in hand.joint_names if n and not n.endswith("_abduct")]
    if len(base_names) != 28:
        raise RuntimeError(f"unexpected baseline hand joint count {len(base_names)}")
    q = np.zeros(hand.state.joint_q.numpy().shape)
    for i, name in enumerate(base_names):
        q[hand.joint_names.index(name)] = recorded_q[i] * hand.convention[name]
    short = [str(n).rsplit("/", 1)[-1] for n in source["body_names"]]
    for row in hand.free_joint_rows:
        body = int(hand.model.joint_child.numpy()[row["joint"]])
        name = hand.body_names_all[body]
        pose = source["initial_body_q"][short.index(name)].astype(float).copy()
        if side == "right":
            pose[:3] = S @ pose[:3] + SHIFT
            pose[3:] = Rotation.from_matrix(
                S @ Rotation.from_quat(pose[3:]).as_matrix() @ S
            ).as_quat()
        q[row["q_start"] : row["q_start"] + 3] = pose[:3]
        q[row["q_start"] + 3 : row["q_start"] + 7] = pose[3:]
    return q


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_metadata(hand, side, xml, q0, solver_profile="elliptic100"):
    flags = hand.model.shape_flags.numpy()
    collision = hand.collision_configuration()
    return dict(
        side=side,
        contact_detection_audit=hand.contact_detection_audit,
        object_xml=str(Path(xml).relative_to(ROOT)),
        object_xml_sha256=sha256_file(xml),
        prototype=dict(
            collision_surface=hand.collision_surface,
            finger_profile=hand.finger_profile,
            mcp_lateral=hand.mcp_lateral,
            mcp_lateral_limit_deg=hand.mcp_lateral_limit_deg,
            coordination=hand.coordination,
            pip_dip_ratio=hand.pip_dip_ratio,
            self_contact_tactile=hand.self_contact_tactile_enabled,
            finger_radius_scale=hand.finger_radius_scale,
            wrist=hand.wrist,
            iterations=hand.rigid.mj_model.opt.iterations,
        ),
        position=list(hand.position),
        orientation=list(hand.orientation),
        gravity=hand.model.gravity.numpy().tolist(),
        surface_provenance=hand.surface_provenance,
        collision_configuration=collision,
        skin_manifest=hand.skin_manifest,
        model=dict(
            body_count=int(hand.model.body_count),
            shape_count=int(hand.model.shape_count),
            joint_count=int(hand.model.joint_count),
            hand_body_count=int(hand.hand_body_count),
            hand_dof_count=int(hand.hand_dof_count),
            prop_body_count=int(hand.prop_body_count),
            prop_dof_start=int(hand.prop_dof_start),
            prop_dof_count=int(hand.prop_dof_count),
            item=int(hand.item),
            item_mass_kg=float(hand.model.body_mass.numpy()[hand.item]),
            shape_gap_m=sorted(
                set(np.round(hand.model.shape_gap.numpy()[hand.skin_shapes], 9).tolist())
            ),
            skin_collide_shapes_enabled=bool(
                np.all((flags[hand.skin_shapes] & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0)
            ),
            skin_collision_filter_pair_count=len(
                collision["internal_skin_filter_pairs"]
            ),
            body_names=hand.body_names_all,
            action_names=hand.action_names,
            action_lower=hand.action_lower.tolist(),
            action_upper=hand.action_upper.tolist(),
            signs=hand.signs.tolist(),
            shape_material_mu=sorted(
                set(np.round(hand.model.shape_material_mu.numpy(), 6).tolist())
            ),
        ),
        control=dict(
            dt_s=DT,
            control_dt_s=CONTROL_DT,
            substeps_per_control=int(round(CONTROL_DT / DT)),
            penetration_gate_mm=PENETRATION_GATE_MM,
            self_force_gate_N=SELF_FORCE_GATE_N,
            hand_environment_gate_N=HAND_ENV_FORCE_GATE_N,
            solver=dict(
                profile=solver_profile,
                cone=hand.rigid.mj_model.opt.cone,
                impratio=float(hand.rigid.mj_model.opt.impratio),
                iterations=int(hand.rigid.mj_model.opt.iterations),
                integrator=int(hand.rigid.mj_model.opt.integrator),
                use_mujoco_cpu=True,
            ),
            torque_caps=dict(
                thumb=0.2,
                index=0.1,
                other_fingers=float(hand.caps.numpy()[hand.action_indices[6]]),
                lateral=float(
                    hand.caps.numpy()[hand.action_indices[hand.action_names.index("digit_2_abduct")]]
                ),
            ),
        ),
        initial_q=q0.tolist(),
        q_sha256=hashlib.sha256(np.ascontiguousarray(q0).tobytes()).hexdigest(),
    )


class SubstepRecorder:
    """Per-substep contact peaks and hard-stop trip flag.

    Runs after every physics substep.  It reads the MuJoCo contact array that
    ``HandRuntime._read_cpu_contacts`` has just converted, so no extra physics
    evaluation is performed.
    """

    def __init__(self, hand):
        self.hand = hand
        self.shape_body = hand.model.shape_body.numpy()
        self.item = hand.item
        self.thumb = hand.body_names.index("link_1_2")
        self.index = hand.body_names.index("link_2_3")
        self.hand_bodies = hand.hand_body_count
        self.time = []
        self.max_penetration_mm = []
        self.self_force_N = []
        self.hand_environment_N = []
        self.thumb_N = []
        self.index_N = []
        self.other_hand_N = []
        self.support_N = []
        self.trip = None
        self.count = 0

    def __call__(self):
        hand = self.hand
        contacts = hand.contacts
        n = int(contacts.rigid_contact_count.numpy()[0])
        s0 = contacts.rigid_contact_shape0.numpy()[:n]
        s1 = contacts.rigid_contact_shape1.numpy()[:n]
        force = contacts.force.numpy()[:n, :3]
        normal = contacts.rigid_contact_normal.numpy()[:n]
        distance = hand.rigid.mj_data.contact.dist[:n]
        if not (
            np.isfinite(hand.state.body_q.numpy()).all()
            and np.isfinite(hand.state.joint_q.numpy()).all()
            and np.isfinite(hand.state.joint_qd.numpy()).all()
            and np.isfinite(force).all()
            and np.isfinite(normal).all()
            and np.isfinite(distance).all()
        ):
            self.trip = "nonfinite_contact"
            raise RuntimeError(self.trip)
        sb = self.shape_body
        penetration = 0.0
        self_force = 0.0
        environment = 0.0
        loads = np.zeros(4)
        for j in range(n):
            a, b = int(sb[s0[j]]), int(sb[s1[j]])
            magnitude = float(np.linalg.norm(force[j]))
            a_hand = 0 <= a < self.hand_bodies
            b_hand = 0 <= b < self.hand_bodies
            if a_hand and b_hand:
                self_force = max(self_force, magnitude)
            if a_hand != b_hand and self.item not in (a, b):
                environment = max(environment, magnitude)
            if a_hand or b_hand or self.item in (a, b):
                penetration = max(penetration, max(0.0, -float(distance[j])) * 1000.0)
            if self.item not in (a, b):
                continue
            on_item = force[j] if a == self.item else -force[j]
            other = b if a == self.item else a
            group = (
                0
                if other == self.thumb
                else 1
                if other == self.index
                else 2
                if 0 <= other < self.hand_bodies
                else 3
            )
            loads[group] += abs(float(np.dot(on_item, normal[j])))
        self.count += 1
        self.time.append(float(hand.time))
        self.max_penetration_mm.append(penetration)
        self.self_force_N.append(self_force)
        self.hand_environment_N.append(environment)
        self.thumb_N.append(loads[0])
        self.index_N.append(loads[1])
        self.other_hand_N.append(loads[2])
        self.support_N.append(loads[3])
        if penetration > PENETRATION_GATE_MM:
            self.trip = f"penetration_{penetration:.3f}mm"
            raise RuntimeError(self.trip)
        if self_force > SELF_FORCE_GATE_N:
            self.trip = f"self_force_{self_force:.3f}N"
            raise RuntimeError(self.trip)
        if environment > HAND_ENV_FORCE_GATE_N:
            self.trip = f"hand_environment_{environment:.3f}N"
            raise RuntimeError(self.trip)

    def arrays(self):
        return {
            "substep_time_s": np.asarray(self.time, dtype=float),
            "substep_max_penetration_mm": np.asarray(self.max_penetration_mm),
            "substep_self_force_N": np.asarray(self.self_force_N),
            "substep_hand_environment_N": np.asarray(self.hand_environment_N),
            "substep_thumb_N": np.asarray(self.thumb_N),
            "substep_index_N": np.asarray(self.index_N),
            "substep_other_hand_N": np.asarray(self.other_hand_N),
            "substep_support_N": np.asarray(self.support_N),
        }

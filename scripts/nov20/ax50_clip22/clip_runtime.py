"""AX50 v3 hand + Scene 22 dual-ear snap clip (exact original socket/plug/ear physics)."""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
sys.path.insert(0, str(ROOT / "outputs/ax50_visualskin_v3_0_0"))
sys.path.insert(0, str(ROOT / "scripts/nov20/ax50_keys17"))

import ax50_visualskin  # noqa: F401,E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
import newton  # noqa: E402

import damped_adapter  # noqa: E402
import pair_damping  # noqa: E402

SRC_XML = ROOT / "outputs/nov20/clip22/hand.xml"
OUT_DIR = ROOT / "outputs/nov20/ax50_clip22"
CLEAN_XML = OUT_DIR / "clip_clean.xml"
PLUG_ORIGIN = np.array([-0.0990772822593507, 0.01930136574027541, 0.0680988705135962], dtype=float)


@wp.kernel
def wrist_pd(
    q: wp.array(dtype=float),
    qd: wp.array(dtype=float),
    target: wp.array(dtype=float),
    caps: wp.array(dtype=float),
    idx: wp.array(dtype=int),
    force: wp.array(dtype=float),
):
    i = wp.tid()
    j = idx[i]
    kp = 4.0
    kd = 0.08
    cap = caps[j]
    if j < 3:
        kp = 2000.0
        kd = 42.0
        cap = 20.0
    elif j < 6:
        kp = 100.0
        kd = 2.5
        cap = 8.0
    force[j] = wp.clamp(kp * (target[j] - q[j]) - kd * qd[j], -cap, cap)


damped_adapter.control_pd_subset = wrist_pd


@wp.kernel
def ear_spring_kernel(
    q: wp.array(dtype=float),
    q_idx0: int,
    q_idx1: int,
    dof_idx0: int,
    dof_idx1: int,
    k_spring: float,
    joint_f: wp.array(dtype=float),
):
    q0 = q[q_idx0]
    q1 = q[q_idx1]
    c0 = wp.clamp(q0, 0.0, 0.0038)
    c1 = wp.clamp(q1, 0.0, 0.0038)
    joint_f[dof_idx0] = -k_spring * q0 - 4000.0 * (q0 - c0)
    joint_f[dof_idx1] = -k_spring * q1 - 4000.0 * (q1 - c1)


@wp.kernel
def set_prop_damping(
    count: wp.array(dtype=int),
    shape: wp.array(dtype=int),
    is_prop: wp.array(dtype=int),
    kd: float,
    values: wp.array(dtype=float),
):
    i = wp.tid()
    if i < count[0] and is_prop[shape[i]] != 0:
        values[i] = kd


class ClipVBD(pair_damping.KeyPairVBD):
    """KeyPairVBD plus clip-22 soft-contact stiffness/damping override."""

    def _refresh_body_particle_contact_state(self, contacts, refresh):
        super()._refresh_body_particle_contact_state(contacts, refresh)
        for shape in getattr(self, "extra_palm_shapes", []):
            wp.launch(
                pair_damping.set_pair_damping,
                contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_barycentric,
                    contacts.soft_contact_shape,
                    shape,
                    self.pair_palm_count,
                    0.5,
                    self.body_particle_contact_material_kd,
                ],
            )
        flags = getattr(self, "prop_shape_flags", None)
        if contacts.soft_contact_count is not None and flags is not None:
            ke = getattr(self, "prop_contact_ke", None)
            if ke is not None:
                wp.launch(
                    set_prop_damping,
                    contacts.soft_contact_max,
                    inputs=[
                        contacts.soft_contact_count,
                        contacts.soft_contact_shape,
                        flags,
                        float(ke),
                        self.body_particle_contact_material_ke,
                    ],
                )
            wp.launch(
                set_prop_damping,
                contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_shape,
                    flags,
                    float(getattr(self, "prop_contact_kd", 0.35)),
                    self.body_particle_contact_material_kd,
                ],
            )


pair_damping.KeyPairVBD = ClipVBD


def clean_clip_xml(src: Path = SRC_XML, dst: Path = CLEAN_XML) -> dict:
    """Strip legacy hand_111 body and handgeom contact pairs; keep socket/plug/ears identical."""
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")
    for tag in ("actuator", "sensor", "tendon", "equality"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)
    for b in list(world):
        if b.tag == "body" and b.attrib.get("name") != "plug":
            world.remove(b)
    # Remove floor geom? Keep floor so landing/socket sits on same ground reference
    # Keep all plug-vs-socket contact pairs, remove any pair referencing handgeom*
    contact = root.find("contact")
    kept_pairs = 0
    if contact is not None:
        for p in list(contact):
            g1 = p.attrib.get("geom1", "")
            g2 = p.attrib.get("geom2", "")
            if g1.startswith("handgeom") or g2.startswith("handgeom"):
                contact.remove(p)
            else:
                kept_pairs += 1
    ET.indent(tree, space=" ")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return {
        "source": str(src),
        "clean": str(dst),
        "kept_bodies": [b.attrib.get("name") for b in world.iter("body")],
        "kept_pairs": kept_pairs,
    }


class ClipRuntime(damped_adapter.AX50BrushRuntime):
    """AX50 hand + exact original Scene 22 dual-ear snap clip."""

    def __init__(self, *args, clip_xml=None, k_spring=90.0, **kwargs):
        self.source_xml = Path(clip_xml or SRC_XML)
        self.k_spring = float(k_spring)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.clean_xml = CLEAN_XML
        self.clean_summary = clean_clip_xml(self.source_xml, self.clean_xml)
        super().__init__(*args, **kwargs)

    def _add_brush(self, b):
        b.default_joint_cfg.target_ke = 0.0
        b.default_joint_cfg.target_kd = 0.0
        from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
        if isinstance(b._shape_collision_filter_pairs, list):
            previous = list(b._shape_collision_filter_pairs)
            restored = _BuilderShapeCollisionFilterPairs()
            for pair in previous:
                restored.append(pair)
            b._shape_collision_filter_pairs = restored
        b.add_mjcf(str(self.clean_xml), collapse_fixed_joints=False)
        labels = [str(x) for x in b.body_label]
        joints = [str(x) for x in b.joint_label]
        self.plug_body = next(i for i, n in enumerate(labels) if n.rsplit("/", 1)[-1] == "plug")
        self.ear0_body = next(i for i, n in enumerate(labels) if n.rsplit("/", 1)[-1] == "ear0")
        self.ear1_body = next(i for i, n in enumerate(labels) if n.rsplit("/", 1)[-1] == "ear1")
        self.prop_body_count = int(b.body_count - self.hand_body_count)

        jnames = [n.rsplit("/", 1)[-1] for n in joints]
        self.plug_q_start = int(b.joint_q_start[jnames.index("plugfree")])
        self.ear0_q_idx = int(b.joint_q_start[jnames.index("travel0")])
        self.ear1_q_idx = int(b.joint_q_start[jnames.index("travel1")])
        self.ear0_dof_idx = int(b.joint_qd_start[jnames.index("travel0")])
        self.ear1_dof_idx = int(b.joint_qd_start[jnames.index("travel1")])
        for dof in (self.ear0_dof_idx, self.ear1_dof_idx):
            b.joint_target_ke[dof] = 0.0
            b.joint_target_kd[dof] = 0.0
            b.joint_target_mode[dof] = newton.JointTargetMode.NONE

    def _build(self, iterations, indent, gravity, scene_builder):
        super()._build(iterations, indent, gravity, scene_builder)
        m = self.model
        shape_body = m.shape_body.numpy()
        flags = np.array(
            [1 if (int(b) in (self.plug_body, self.ear0_body, self.ear1_body) or int(b) < 0) else 0 for b in shape_body],
            dtype=int,
        )
        self.prop_shape_flags_np = flags
        self.vbd.extra_palm_shapes = [
            i for i, label in enumerate(m.shape_label)
            if str(label).endswith(("/link_2_0/palm_tile_12", "/link_2_0/palm_tile_14"))
        ]
        self.vbd.prop_shape_flags = wp.array(flags, dtype=int)
        self.vbd.prop_contact_ke = float(os.environ.get("CLIP_KE", "500.0"))
        self.vbd.prop_contact_kd = float(os.environ.get("CLIP_KD", "0.45"))
        # Match original hand-vs-plug/ear friction (~1.0) on ear pads/lips
        mu = m.shape_material_mu.numpy()
        for idx_s, b_id in enumerate(shape_body):
            if int(b_id) in (self.ear0_body, self.ear1_body):
                mu[idx_s] = 1.0
        m.shape_material_mu.assign(mu)

    def step(self, dt=0.000125):
        wp.launch(
            ear_spring_kernel,
            1,
            inputs=[
                self.state.joint_q,
                self.ear0_q_idx,
                self.ear1_q_idx,
                self.ear0_dof_idx,
                self.ear1_dof_idx,
                self.k_spring,
                self.control.joint_f,
            ],
        )
        super().step(dt)

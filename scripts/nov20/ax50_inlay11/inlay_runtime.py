"""AX50 v3 hand + Scene 11 stone flake inlay (exact original wood slot & pentagonal flake)."""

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

SRC_XML = ROOT / "outputs/nov20/inlay11/seated_release.xml"
if not SRC_XML.exists():
    SRC_XML = ROOT / "outputs/nov20/inlay11/aligned.xml"
OUT_DIR = ROOT / "outputs/nov20/ax50_inlay11"
CLEAN_XML = OUT_DIR / "inlay_clean.xml"

SLOT_XY = np.array([-0.102, 0.030], dtype=float)
SLOT_YAW = 0.70
INIT_POS = np.array([-0.093, 0.003, 0.0314], dtype=float)
INIT_YAW = 0.20
OUTLINE = np.array([[-10, -6], [10, -6], [10, 1], [5, 6], [-10, 6]], dtype=float) * 0.001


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
        kp = 1500.0
        kd = 35.0
        cap = 15.0
    elif j < 6:
        kp = 80.0
        kd = 2.0
        cap = 6.0
    force[j] = wp.clamp(kp * (target[j] - q[j]) - kd * qd[j], -cap, cap)


damped_adapter.control_pd_subset = wrist_pd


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


class InlayVBD(pair_damping.KeyPairVBD):
    """KeyPairVBD plus inlay-11 soft-contact stiffness/damping override."""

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
                    float(getattr(self, "prop_contact_kd", 0.50)),
                    self.body_particle_contact_material_kd,
                ],
            )


pair_damping.KeyPairVBD = InlayVBD


def clean_inlay_xml(src: Path = SRC_XML, dst: Path = CLEAN_XML, item_pos=None, item_yaw=None) -> dict:
    """Strip legacy hand_111 body and its contact pairs; keep wood slot + pentagonal flake identical."""
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")
    for tag in ("actuator", "sensor", "tendon", "equality"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)
    hand_geoms = set()
    for b in list(world):
        if b.tag == "body" and b.attrib.get("name") != "item":
            for g in b.iter("geom"):
                if g.get("name"):
                    hand_geoms.add(g.get("name"))
            world.remove(b)
    item = next(b for b in world.findall("body") if b.attrib.get("name") == "item")
    if item_pos is not None:
        item.set("pos", " ".join(str(float(x)) for x in item_pos))
    if item_yaw is not None:
        item.set("euler", f"0 0 {float(item_yaw)}")
    # Remove legacy hand_111 meshes from asset? Keep flake & wood_key meshes only so load is fast
    asset = root.find("asset")
    if asset is not None:
        for m in list(asset):
            if m.get("name") not in ("flake", "wood_key"):
                asset.remove(m)
    contact = root.find("contact")
    kept_pairs = 0
    if contact is not None:
        for p in list(contact):
            g1 = p.attrib.get("geom1", "")
            g2 = p.attrib.get("geom2", "")
            if g1 in hand_geoms or g2 in hand_geoms or g1.startswith("handgeom") or g2.startswith("handgeom"):
                contact.remove(p)
            else:
                kept_pairs += 1
    ET.indent(tree, space=" ")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return {"source": str(src), "clean": str(dst), "kept_pairs": kept_pairs}


class InlayRuntime(damped_adapter.AX50BrushRuntime):
    """AX50 hand + exact original Scene 11 wood slot & pentagonal stone flake."""

    def __init__(self, *args, inlay_xml=None, **kwargs):
        self.source_xml = Path(inlay_xml or SRC_XML)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.clean_xml = CLEAN_XML
        self.clean_summary = clean_inlay_xml(self.source_xml, self.clean_xml, item_pos=INIT_POS, item_yaw=INIT_YAW)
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
        self.item_body = next(i for i, n in enumerate(labels) if n.rsplit("/", 1)[-1] == "item")
        self.prop_body_count = int(b.body_count - self.hand_body_count)

    def _build(self, iterations, indent, gravity, scene_builder):
        super()._build(iterations, indent, gravity, scene_builder)
        m = self.model
        shape_body = m.shape_body.numpy()
        flags = np.array(
            [1 if (int(b) == self.item_body or int(b) < 0) else 0 for b in shape_body],
            dtype=int,
        )
        self.prop_shape_flags_np = flags
        self.vbd.extra_palm_shapes = [
            i for i, label in enumerate(m.shape_label)
            if str(label).endswith(("/link_2_0/palm_tile_12", "/link_2_0/palm_tile_14"))
        ]
        self.vbd.prop_shape_flags = wp.array(flags, dtype=int)
        self.vbd.prop_contact_ke = float(os.environ.get("INLAY_KE", "220.0"))
        self.vbd.prop_contact_kd = float(os.environ.get("INLAY_KD", "0.60"))
        mu = m.shape_material_mu.numpy()
        for idx_s, b_id in enumerate(shape_body):
            if int(b_id) == self.item_body:
                mu[idx_s] = 0.90
        m.shape_material_mu.assign(mu)

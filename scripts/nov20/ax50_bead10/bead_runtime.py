"""AX50 rigid-tactile hand + Scene 10 bone bead threading (exact original 12-arc ring & rod)."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
RIGID_REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
sys.path.insert(0, str(RIGID_REPO))

from ax50_rigid import HandRuntime
import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation as R

SRC_XML = ROOT / "outputs/nov20/bead10/bead10.xml"
OUT_DIR = ROOT / "outputs/nov20/ax50_bead10"
CLEAN_XML = OUT_DIR / "bead_clean.xml"

ROD_XY = np.array([-0.102, 0.034], dtype=float)
INIT_POS = np.array([-0.093, 0.003, 0.0332], dtype=float)
INIT_YAW = 0.20
ZT = 0.038
ZB = 0.021
H = 0.006
RAD = 0.0016
HOLE = 0.003
N_ARC = 12


def measure(pose):
    """Exact support-function axial insertion depth (mm), wall gap (mm), and tilt (deg) from bead10.py."""
    rot = R.from_quat(pose[3:]).inv()
    d = rot.apply([0.0, 0.0, 1.0])
    tip = rot.apply(np.r_[ROD_XY, ZT] - pose[:3])
    foot = tip - (ZT - ZB) * d
    if d[2] < 0.15:
        return 0.0, -1.0, 180.0
    lo = max(-H, foot[2] - RAD * np.linalg.norm(d[:2]))
    hi = min(H, tip[2] + RAD * np.linalg.norm(d[:2]))
    tilt = float(np.rad2deg(np.arccos(np.clip(d[2], -1.0, 1.0))))
    if hi <= lo:
        return 0.0, 1.0, tilt
    normals = np.c_[
        np.cos((np.arange(N_ARC) + 0.5) * 2.0 * np.pi / N_ARC),
        np.sin((np.arange(N_ARC) + 0.5) * 2.0 * np.pi / N_ARC),
    ]
    sl = d[:2] / d[2]
    spread = RAD * np.sqrt(1.0 + (normals @ sl) ** 2)
    gap = min(
        float(np.min(HOLE * np.cos(np.pi / N_ARC) - normals @ (tip[:2] + sl * (z - tip[2])) - spread))
        for z in (lo, hi)
    )
    return float(np.clip(tip[2] + H, 0.0, 2.0 * H) * 1000.0), float(gap * 1000.0), tilt


def clean_bead_xml(src: Path = SRC_XML, dst: Path = CLEAN_XML, bead_pos=None, bead_quat_xyzw=None) -> Path:
    """Strip legacy hand_111 body/meshes/pairs; keep exact pickup_pad, plinth, rod, and 12-arc bead."""
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")
    for tag in ("actuator", "sensor", "tendon", "equality"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)
    hand_geoms = set()
    for b in list(world):
        if b.tag == "body" and b.attrib.get("name") != "bead":
            for g in b.iter("geom"):
                if g.get("name"):
                    hand_geoms.add(g.get("name"))
            world.remove(b)
    bead = next(b for b in world.findall("body") if b.attrib.get("name") == "bead")
    if bead_pos is not None:
        bead.set("pos", " ".join(str(float(x)) for x in bead_pos))
    if bead_quat_xyzw is not None:
        q = bead_quat_xyzw
        bead.attrib.pop("euler", None)
        bead.set("quat", f"{q[3]} {q[0]} {q[1]} {q[2]}")  # MuJoCo wxyz
    asset = root.find("asset")
    if asset is not None:
        for m in list(asset):
            if not str(m.get("name", "")).startswith("arc"):
                asset.remove(m)
    contact = root.find("contact")
    if contact is not None:
        for p in list(contact):
            g1, g2 = p.attrib.get("geom1", ""), p.attrib.get("geom2", "")
            if g1 in hand_geoms or g2 in hand_geoms or g1.startswith("handgeom") or g2.startswith("handgeom"):
                contact.remove(p)
    ET.indent(tree, space=" ")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return dst


def create_bead_hand(position, orientation, device="cuda:0", mu=0.90):
    """Instantiate AX50 rigid-tactile left hand + Scene 10 bead & rod in one Newton model."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_bead_xml(SRC_XML, CLEAN_XML)

    def add_scene(b):
        from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
        if isinstance(b._shape_collision_filter_pairs, list):
            prev = list(b._shape_collision_filter_pairs)
            restored = _BuilderShapeCollisionFilterPairs()
            for pair in prev:
                restored.append(pair)
            b._shape_collision_filter_pairs = restored
        b.add_mjcf(str(CLEAN_XML), collapse_fixed_joints=False)

    h = HandRuntime(
        side="left",
        wrist="six_axis",
        position=position,
        orientation=orientation,
        gravity=(0.0, 0.0, -9.81),
        device=device,
        scene_builder=add_scene,
    )
    h.bead_body = next(i for i, n in enumerate(h.model.body_label) if str(n).rsplit("/", 1)[-1] == "bead")
    h.hand_body_count = len(h.body_names)
    # Match friction on hand/bead contact
    sb = h.model.shape_body.numpy()
    cur_mu = h.model.shape_material_mu.numpy()
    for si, bi in enumerate(sb):
        if int(bi) == h.bead_body or (0 <= int(bi) < h.hand_body_count):
            cur_mu[si] = float(mu)
    h.model.shape_material_mu.assign(cur_mu.astype(np.float32))
    h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    return h

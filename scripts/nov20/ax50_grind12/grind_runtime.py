"""AX50 RigidTactile runtime for Scene 12 (Reciprocating Grinding)."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as R

RIGID_REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
if str(RIGID_REPO) not in sys.path:
    sys.path.insert(0, str(RIGID_REPO))

# MUST import ax50_rigid before newton
from ax50_rigid import HandRuntime  # noqa: E402
import newton  # noqa: E402
from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
OUT_DIR = ROOT / 'outputs/nov20/ax50_grind12'
SRC_XML = ROOT / 'outputs/nov20/grind12/verified.xml'
CLEAN_XML = OUT_DIR / 'grind_clean.xml'

STONE_INIT_POS = np.array([-0.093, 0.003, 0.03165], dtype=float)
GRIP_LOCAL = np.array([0.0, 0.0, 0.0003], dtype=float)  # center of grip ellipsoid

def ensure_clean_xml():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(SRC_XML)
    root = tree.getroot()
    wb = root.find('worldbody')
    # Remove legacy hand_111 bodies, actuators, tendons, sensors, and hand contact pairs
    for b in list(wb):
        name = b.get('name', '')
        if b.tag == 'body' and name != 'stone':
            wb.remove(b)
    for tag in ('actuator', 'tendon', 'sensor', 'equality', 'keyframe'):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    # Keep only stone-bed contact pairs (mu=0.34, soft bed solref/solimp)
    stone_geoms = {g.get('name') for g in wb.find('body[@name="stone"]').iter('geom')}
    bed_geoms = {f'bed{i}' for i in range(5)}
    con = root.find('contact')
    if con is not None:
        for child in list(con):
            if child.tag == 'pair':
                g1, g2 = child.get('geom1', ''), child.get('geom2', '')
                if not ((g1 in stone_geoms and g2 in bed_geoms) or (g2 in stone_geoms and g1 in bed_geoms)):
                    con.remove(child)
            else:
                con.remove(child)
    tree.write(CLEAN_XML, encoding='utf-8', xml_declaration=True)
    return CLEAN_XML

def create_grind_hand(position, orientation, device='cuda:0', hand_mu=0.95, bed_mu=0.34):
    xml_path = ensure_clean_xml()

    def add_scene(b):
        if isinstance(b._shape_collision_filter_pairs, list):
            fp = _BuilderShapeCollisionFilterPairs(); [fp.append(pair) for pair in list(b._shape_collision_filter_pairs)]; b._shape_collision_filter_pairs = fp
        b.add_mjcf(str(xml_path), collapse_fixed_joints=False, ignore_names=['floor'])

    h = HandRuntime(
        side='left',
        wrist='six_axis',
        position=position,
        orientation=orientation,
        gravity=(0.0, 0.0, -9.81),
        device=device,
        scene_builder=add_scene,
    )
    # Configure per-shape friction: hand=hand_mu (0.95), stone & bed=bed_mu (0.34)
    sb = h.model.shape_body.numpy()
    mu = h.model.shape_material_mu.numpy().copy()
    for si in range(h.model.shape_count):
        b_id = int(sb[si])
        if 0 <= b_id < h.hand_body_count:
            mu[si] = hand_mu
        else:
            mu[si] = bed_mu
    h.model.shape_material_mu.assign(mu.astype(np.float32))
    h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    # Identify stone body and shape categories
    h.stone_body = next(i for i, lbl in enumerate(h.model.body_label) if str(lbl).rsplit('/', 1)[-1] == 'stone')
    h.slabels = [str(x).rsplit('/', 1)[-1] for x in h.model.shape_label]
    h.sb = sb
    h.sole_shapes = {i for i, lbl in enumerate(h.slabels) if lbl.startswith('sole')}
    h.bed_shapes = {i for i, lbl in enumerate(h.slabels) if lbl.startswith('bed')}
    h.thumb_bodies = {i for i, n in enumerate(h.body_names) if n.startswith('link_1_')}
    h.long_bodies = {i for i, n in enumerate(h.body_names) if n.startswith(('link_2_', 'link_3_', 'link_4_', 'link_5_'))}
    return h

def read_stone_metrics(h):
    bq = h.state.body_q.numpy()
    bqd = h.state.body_qd.numpy()
    pose = bq[h.stone_body].copy()
    vel = bqd[h.stone_body, :3].copy()  # linear velocity (Newton body_qd is [vx,vy,vz,wx,wy,wz] or check!)
    rot = R.from_quat(pose[3:])
    rmat = rot.as_matrix()
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(rmat[2, 2], -1.0, 1.0))))
    # Front/rear vertical height difference along sole1 (x = +-35mm)
    p_front = pose[:3] + rmat @ np.array([0.035, 0.0, 0.0])
    p_rear = pose[:3] + rmat @ np.array([-0.035, 0.0, 0.0])
    edge_delta_mm = float(abs(p_front[2] - p_rear[2]) * 1000.0)

    rec = h.contact_records()
    total_N = fore_N = aft_N = hand_bed_N = 0.0
    thumb_N = long_N = 0.0
    tan_force_on_stone = np.zeros(3, dtype=float)
    pts = []
    sb = h.sb

    for j in range(len(rec['shape0'])):
        s0, s1 = int(rec['shape0'][j]), int(rec['shape1'][j])
        b0, b1 = int(sb[s0]), int(sb[s1])
        f0 = np.asarray(rec['force_on_shape0_world_N'][j], dtype=float)
        n0 = np.asarray(rec['normal_world'][j], dtype=float)
        fn = float(abs(np.dot(f0, n0)))
        if fn < 1e-5:
            continue
        # Check hand-bed contact
        if (0 <= b0 < h.hand_body_count and s1 in h.bed_shapes) or (0 <= b1 < h.hand_body_count and s0 in h.bed_shapes):
            hand_bed_N += fn
        if h.stone_body not in (b0, b1):
            continue
        if b0 == h.stone_body:
            s_stone, s_oth, b_oth = s0, s1, b1
            f_on_stone = f0
        else:
            s_stone, s_oth, b_oth = s1, s0, b0
            f_on_stone = -f0
        if b_oth in h.thumb_bodies:
            thumb_N += fn
        elif b_oth in h.long_bodies:
            long_N += fn
        elif s_stone in h.sole_shapes and s_oth in h.bed_shapes:
            pos_w = np.asarray(rec['point_on_shape0_world_m'][j], dtype=float)
            loc = rot.inv().apply(pos_w - pose[:3])
            total_N += fn
            if loc[0] > 0.0:
                fore_N += fn
            else:
                aft_N += fn
            if fn > 0.001:
                pts.append((float(loc[0]), float(loc[1])))
            # Tangential force on stone (remove normal component)
            f_tan = f_on_stone - np.dot(f_on_stone, n0) * n0
            tan_force_on_stone += f_tan

    hull_mm2 = 0.0
    if len(pts) > 2:
        try:
            hull_mm2 = float(ConvexHull(pts).volume * 1e6)
        except QhullError:
            hull_mm2 = 0.0

    held = (thumb_N > 0.01) and (long_N > 0.01)
    return dict(
        pose=pose, vel=vel, total_N=total_N, fore_N=fore_N, aft_N=aft_N,
        hull_mm2=hull_mm2, tilt_deg=tilt_deg, edge_delta_mm=edge_delta_mm,
        held=held, thumb_N=thumb_N, long_N=long_N, hand_bed_N=hand_bed_N,
        tan_fx=float(tan_force_on_stone[0]), tan_fy=float(tan_force_on_stone[1]),
        tan_mag=float(np.linalg.norm(tan_force_on_stone)),
    )

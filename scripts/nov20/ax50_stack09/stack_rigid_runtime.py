"""AX50 RigidTactile runtime for Scene 09 (Irregular Stone Stacking)."""
import sys
import xml.etree.ElementTree as ET
import trimesh
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

RIGID_REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
if str(RIGID_REPO) not in sys.path:
    sys.path.insert(0, str(RIGID_REPO))

from ax50_rigid import HandRuntime  # noqa: E402
import newton  # noqa: E402
from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
OUT_DIR = ROOT / 'outputs/nov20/ax50_stack09'
SRC_XML = ROOT / 'outputs/nov20/stack09/stack09.xml'
CLEAN_XML = OUT_DIR / 'stack_clean.xml'

UPPER_INIT = np.array([-0.093, 0.003, 0.0314], dtype=float)
UPPER_YAW = 0.20
LOWER_INIT = np.array([-0.102, 0.034, 0.0131], dtype=float)

def ensure_clean_xml(upper_pos=None, upper_euler=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(SRC_XML)
    root = tree.getroot()
    wb = root.find('worldbody')
    for b in list(wb):
        name = b.get('name', '')
        if b.tag == 'body' and name not in ('upper', 'lower'):
            wb.remove(b)
    for tag in ('actuator', 'tendon', 'sensor', 'equality', 'keyframe'):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    keep_geoms = {g.get('name') for g in wb.iter('geom')}
    con = root.find('contact')
    if con is not None:
        for child in list(con):
            if child.tag == 'pair' and child.get('geom1') in keep_geoms and child.get('geom2') in keep_geoms:
                continue
            con.remove(child)
    if upper_pos is not None:
        ub = wb.find('body[@name="upper"]')
        ub.set('pos', f'{upper_pos[0]} {upper_pos[1]} {upper_pos[2]}')
    if upper_euler is not None:
        ub = wb.find('body[@name="upper"]')
        ub.set('euler', f'{upper_euler[0]} {upper_euler[1]} {upper_euler[2]}')
    # Populate explicit convex-hull faces for vertex-only meshes so Newton GPU builds solid colliders
    for mesh in root.findall('.//mesh'):
        if mesh.get('vertex') and not mesh.get('face'):
            v = np.fromstring(mesh.get('vertex'), sep=' ').reshape(-1, 3)
            hull = trimesh.convex.convex_hull(v)
            mesh.set('vertex', ' '.join(f'{x:.8g}' for x in hull.vertices.ravel()))
            mesh.set('face', ' '.join(str(int(x)) for x in hull.faces.ravel()))
    path = CLEAN_XML if (upper_pos is None and upper_euler is None) else (OUT_DIR / 'stack_probe_tmp.xml')
    tree.write(path, encoding='utf-8', xml_declaration=True)
    return path

def create_stack_hand(position, orientation, device='cuda:0', mu=0.90, upper_pos=None, upper_euler=None):
    xml_path = ensure_clean_xml(upper_pos=upper_pos, upper_euler=upper_euler)

    def add_scene(b):
        if isinstance(b._shape_collision_filter_pairs, list):
            fp = _BuilderShapeCollisionFilterPairs()
            for pair in list(b._shape_collision_filter_pairs):
                fp.append(pair)
            b._shape_collision_filter_pairs = fp
        b.add_mjcf(str(xml_path), collapse_fixed_joints=False)

    h = HandRuntime(
        side='left',
        wrist='six_axis',
        position=position,
        orientation=orientation,
        gravity=(0.0, 0.0, -9.81),
        device=device,
        scene_builder=add_scene,
    )
    h.model.shape_material_mu.assign(np.full(h.model.shape_count, mu, dtype=np.float32))
    h.rigid = newton.solvers.SolverMuJoCo(
        h.model, use_mujoco_cpu=False, use_mujoco_contacts=True,
        iterations=40, nconmax=4096, njmax=8192,
        integrator='implicitfast', cone='elliptic', impratio=10.0,
    )
    h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    labels = [str(lbl).rsplit('/', 1)[-1] for lbl in h.model.body_label]
    h.upper_body = labels.index('upper')
    h.lower_body = labels.index('lower')
    h.slabels = [str(x).rsplit('/', 1)[-1] for x in h.model.shape_label]
    h.sb = h.model.shape_body.numpy()
    h.i_th = h.body_names.index('link_1_2')
    h.i_ix = h.body_names.index('link_2_3')
    return h

def read_stack_state(h):
    bq = h.state.body_q.numpy()
    up = bq[h.upper_body].copy()
    lo = bq[h.lower_body].copy()
    rot_u = R.from_quat(up[3:]).as_matrix()
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(rot_u[2, 2], -1.0, 1.0))))
    rel_dz_mm = float((up[2] - lo[2]) * 1000.0)
    rel_xy_mm = float(np.linalg.norm(up[:2] - lo[:2]) * 1000.0)
    lower_disp_mm = float(np.linalg.norm(lo[:3] - LOWER_INIT) * 1000.0)
    lift_mm = float((up[2] - UPPER_INIT[2]) * 1000.0)

    rec = h.contact_records()
    sb = h.sb
    f_th = f_ix = f_other = f_hand_lo = f_ul = f_u_env = 0.0
    for j in range(len(rec['shape0'])):
        s0, s1 = int(rec['shape0'][j]), int(rec['shape1'][j])
        b0, b1 = int(sb[s0]), int(sb[s1])
        fn = float(np.linalg.norm(rec['force_on_shape0_world_N'][j]))
        if fn < 1e-5:
            continue
        pair = (b0, b1)
        if h.upper_body in pair and h.lower_body in pair:
            f_ul += fn
        elif h.upper_body in pair:
            oth_b = b1 if b0 == h.upper_body else b0
            if oth_b == h.i_th:
                f_th += fn
            elif oth_b == h.i_ix:
                f_ix += fn
            elif 0 <= oth_b < h.hand_body_count:
                f_other += fn
            else:
                f_u_env += fn
        elif h.lower_body in pair:
            oth_b = b1 if b0 == h.lower_body else b0
            if 0 <= oth_b < h.hand_body_count:
                f_hand_lo += fn

    hand_any = (f_th + f_ix + f_other + f_hand_lo) > 0.001
    pinched = (f_th > 0.005) and (f_ix > 0.005)
    ul_contact = f_ul > 0.001
    u_env_contact = f_u_env > 0.001
    qualified = (
        (not hand_any)
        and (not u_env_contact)
        and ul_contact
        and (tilt_deg <= 10.0)
        and (12.5 <= rel_dz_mm <= 15.5)
        and (rel_xy_mm < 11.0)
    )
    return dict(
        up=up, lo=lo, tilt_deg=tilt_deg, rel_dz_mm=rel_dz_mm, rel_xy_mm=rel_xy_mm,
        lower_disp_mm=lower_disp_mm, lift_mm=lift_mm,
        f_th=f_th, f_ix=f_ix, f_other=f_other, f_hand_lo=f_hand_lo, f_ul=f_ul, f_u_env=f_u_env,
        hand_any=hand_any, pinched=pinched, ul_contact=ul_contact, qualified=qualified,
    )

"""AX50 RigidTactile runtime for Scene 19 (Thin Card Sorting / 5-Card Stack)."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

RIGID_REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
if str(RIGID_REPO) not in sys.path:
    sys.path.insert(0, str(RIGID_REPO))

from ax50_rigid import HandRuntime  # noqa: E402
import newton  # noqa: E402
from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
OUT_DIR = ROOT / 'outputs/nov20/ax50_card19'

# Exact geometry parameters from legacy scripts/nov20/card19.py
CX = -0.123
CY = 0.021
TABLE_Z = 0.067
CARD_TH = 0.0008
CARD_GAP = 0.00002
CARD_COUNT = 5
CARD_COLORS = [
    '0.33 0.40 0.60 1',  # card1 (bottom)
    '0.71 0.44 0.30 1',  # card2
    '0.42 0.59 0.48 1',  # card3
    '0.82 0.69 0.46 1',  # card4
    '0.32 0.65 0.68 1',  # card5 (top)
]

# 16 outer corner vertices of each tapered card (exact match to verify19.py)
CARD_CORNERS = np.array(
    [
        [xx, yy, zz]
        for xx, yw, z0 in [
            (-0.027, 0.015, 0.00021),
            (-0.025, 0.016, 0.0004),
            (0.025, 0.016, 0.0004),
            (0.027, 0.015, 0.00021),
        ]
        for yy in (-yw, yw)
        for zz in (-z0, z0)
    ],
    dtype=float,
)


def build_card_xml(mu_card=0.23, mu_table=0.72, tag='clean'):
    """Generate clean object-only MJCF for 5-card stack + deck_table."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    root = ET.Element('mujoco', model=f'card19_{tag}')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local')
    asset = ET.SubElement(root, 'asset')
    wb = ET.SubElement(root, 'worldbody')

    # Table: exact match to card19.py
    ET.SubElement(
        wb, 'geom',
        name='deck_table',
        type='box',
        pos=f'{CX + 0.012} {CY} {TABLE_Z / 2:.6f}',
        size='0.097 0.058 0.0335',
        rgba='0.30 0.32 0.34 1',
        friction=f'{mu_table} 0.005 0.0001',
    )

    card_geoms = []
    for i in range(CARD_COUNT):
        z_i = TABLE_Z + (i + 0.5) * CARD_TH + (i + 1) * CARD_GAP
        b = ET.SubElement(wb, 'body', name=f'card{i + 1}', pos=f'{CX} {CY} {z_i:.8f}')
        ET.SubElement(b, 'freejoint', name=f'free{i}')
        col = CARD_COLORS[i]
        geoms_i = []

        face_mass = 1350.0 * 0.050 * 0.032 * CARD_TH
        face_name = f'face{i}'
        ET.SubElement(
            b, 'geom',
            name=face_name,
            type='box',
            pos='0 0 0',
            size='0.025 0.016 0.0004',
            rgba=col,
            mass=f'{face_mass:.10g}',
            friction=f'{mu_card} 0.005 0.0001',
        )
        geoms_i.append(face_name)

        for side in (-1, 1):
            pts = np.array(
                [
                    [side * x, y * wid, z * ht]
                    for x, wid, ht in [(0.025, 0.016, 0.0004), (0.027, 0.015, 0.00021)]
                    for y in (-1, 1)
                    for z in (-1, 1)
                ],
                dtype=float,
            )
            vol = ConvexHull(pts).volume
            hull = trimesh.convex.convex_hull(pts)
            mname = f'edge{i}' + ('a' if side < 0 else 'b')
            ET.SubElement(
                asset, 'mesh',
                name=mname,
                vertex=' '.join(f'{v:.8g}' for v in hull.vertices.ravel()),
                face=' '.join(str(int(f)) for f in hull.faces.ravel()),
            )
            ET.SubElement(
                b, 'geom',
                name=mname,
                type='mesh',
                mesh=mname,
                pos='0 0 0',
                rgba=col,
                mass=f'{1350.0 * vol:.10g}',
                friction=f'{mu_card} 0.005 0.0001',
            )
            geoms_i.append(mname)

        card_geoms.append(geoms_i)

    con = ET.SubElement(root, 'contact')

    def add_pair(g1, g2, mu, ref):
        ET.SubElement(
            con, 'pair',
            geom1=g1, geom2=g2,
            friction=f'{mu} {mu} 0.00005 0.000001 0.000001',
            solref=f'{ref} 1',
            solimp='0.95 0.99 0.0001 0.5 2',
        )

    for i, geoms_i in enumerate(card_geoms):
        for g in geoms_i:
            add_pair(g, 'deck_table', mu_table, 0.003)
            for earlier in card_geoms[:i]:
                for o in earlier:
                    add_pair(g, o, mu_card, 0.003)

    path = OUT_DIR / f'card19_{tag}.xml'
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    return path


def create_card_hand(position, orientation, device='cuda:0', mu_card=0.23, mu_table=0.72, mu_hand=0.95, tag='clean'):
    xml_path = build_card_xml(mu_card=mu_card, mu_table=mu_table, tag=tag)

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

    # Set per-shape friction carefully: hand -> mu_hand, table -> mu_table, cards -> mu_card
    slabels = [str(x).rsplit('/', 1)[-1] for x in h.model.shape_label]
    sb = h.model.shape_body.numpy()
    blabels = [str(lbl).rsplit('/', 1)[-1] for lbl in h.model.body_label]

    card_bodies = [blabels.index(f'card{i + 1}') for i in range(CARD_COUNT)]
    card_body_set = set(card_bodies)

    mu_arr = np.full(h.model.shape_count, mu_hand, dtype=np.float32)
    for si, (sl, bidx) in enumerate(zip(slabels, sb)):
        if sl == 'deck_table':
            mu_arr[si] = mu_table
        elif int(bidx) in card_body_set:
            mu_arr[si] = mu_card
    h.model.shape_material_mu.assign(mu_arr)

    # Anti-creep elliptic10 solver (critical for 1.83 g thin cards)
    h.rigid = newton.solvers.SolverMuJoCo(
        h.model,
        use_mujoco_cpu=(__import__('os').environ.get('USE_CPU', '1') == '1'),
        use_mujoco_contacts=True,
        iterations=50,
        nconmax=4096,
        njmax=8192,
        integrator='implicitfast',
        cone='elliptic',
        impratio=10.0,
    )
    h.rigid.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    # Patch mj_model pair_friction & geom_friction directly if needed so exact mu_card / mu_table / mu_hand apply
    # Let's inspect live MuJoCo friction and ensure exact physical friction values:
    mm = h.rigid.mj_model
    # Critically damped fingertip-card contact (matches legacy card19.py solref='0.005 1')
    mm.geom_solref[:, 0] = 0.005
    mm.geom_solref[:, 1] = 1.0
    gnames = [mm.geom(i).name for i in range(mm.ngeom)]
    for gi, gn in enumerate(gnames):
        if '/card' not in gn and 'deck_table' not in gn:
            mm.geom_solimp[gi] = [0.95, 0.99, 0.0001, 0.5, 2.0]
            mm.geom_solmix[gi] = 100.0
    if hasattr(h.rigid, 'mjw_model') and hasattr(h.rigid.mjw_model, 'geom_solref'):
        import warp as wp
        sr_np = np.asarray(mm.geom_solref, dtype=np.float32)
        if h.rigid.mjw_model.geom_solref.ndim == 3:
            sr_np = sr_np[None, :, :]
        wp.copy(h.rigid.mjw_model.geom_solref, wp.array(sr_np, dtype=wp.vec2, device=h.model.device))
    gnames = [mm.geom(i).name for i in range(mm.ngeom)]
    h.card_bodies = card_bodies
    h.card_body_set = card_body_set
    h.slabels = slabels
    h.sb = sb
    h.blabels = blabels
    h.card_shape_map = {}
    for si, bidx in enumerate(sb):
        if int(bidx) in card_body_set:
            h.card_shape_map[si] = card_bodies.index(int(bidx))  # 0..4
    h.table_shapes = {si for si, sl in enumerate(slabels) if sl == 'deck_table'}
    h.hand_shapes = {
        si for si in range(h.model.shape_count)
        if si not in h.card_shape_map and si not in h.table_shapes
    }
    h.mj_card_geom_map = {}
    h.mj_hand_geoms = set()
    h.mj_edge_geoms = set()
    for gi, gn in enumerate(gnames):
        matched = False
        for ci in range(CARD_COUNT):
            if f'/card{ci + 1}/' in gn:
                h.mj_card_geom_map[gi] = ci
                if '/edge' in gn:
                    h.mj_edge_geoms.add(gi)
                matched = True
                break
        if not matched and 'deck_table' not in gn:
            h.mj_hand_geoms.add(gi)
    h.live_mu_info = {
        'npair': int(mm.npair),
        'ngeom': int(mm.ngeom),
    }
    if mm.npair > 0:
        pf = np.asarray(mm.pair_friction[:, 0], dtype=float)
        h.live_mu_info['pair_mu_unique'] = sorted(set(np.round(pf, 4).tolist()))
    gf_cards = [float(mm.geom_friction[i, 0]) for i, n in enumerate(gnames) if 'face' in n or 'edge' in n]
    gf_table = [float(mm.geom_friction[i, 0]) for i, n in enumerate(gnames) if 'deck_table' in n]
    gf_hand = [float(mm.geom_friction[i, 0]) for i, n in enumerate(gnames) if 'face' not in n and 'edge' not in n and 'deck_table' not in n]
    h.live_mu_info['geom_mu_cards'] = sorted(set(np.round(gf_cards, 4).tolist()))
    h.live_mu_info['geom_mu_table'] = sorted(set(np.round(gf_table, 4).tolist()))
    h.live_mu_info['geom_mu_hand_sample'] = sorted(set(np.round(gf_hand, 4).tolist()))[:5]
    return h


def card_poses(h):
    """Return (5, 7) array [x, y, z, qx, qy, qz, qw] for card1..card5."""
    bq = h.state.body_q.numpy()
    return np.array([bq[b] for b in h.card_bodies], dtype=float)


def card_contacts(h):
    """Return dict with hand-top force/count, hand-other count, card-card edge count, layer normal loads."""
    top_f = 0.0
    top_n = 0
    other_n = 0
    edge_n = 0
    loads = np.zeros(4, dtype=float)
    top_fx = 0.0
    if str(h.device) == 'cpu':
        import mujoco as mj
        mm, dd = h.rigid.mj_model, h.rigid.mj_data
        f6 = np.zeros(6, dtype=float)
        for j in range(dd.ncon):
            co = dd.contact[j]
            if co.dist > 0.0 or co.efc_address < 0:
                continue
            g0, g1 = int(co.geom1), int(co.geom2)
            c0 = h.mj_card_geom_map.get(g0, -1)
            c1 = h.mj_card_geom_map.get(g1, -1)
            if c0 < 0 and c1 < 0:
                continue
            mj.mj_contactForce(mm, dd, j, f6)
            fn = float(f6[0])
            if fn < 1e-6:
                continue
            if c0 >= 0 and c1 >= 0:
                lo, hi = (c0, c1) if c0 < c1 else (c1, c0)
                if hi == lo + 1:
                    loads[lo] += fn
                if g0 in h.mj_edge_geoms or g1 in h.mj_edge_geoms:
                    edge_n += 1
            elif (c0 >= 0 and g1 in h.mj_hand_geoms) or (c1 >= 0 and g0 in h.mj_hand_geoms):
                ci = c0 if c0 >= 0 else c1
                # Contact frame rows: frame[0:3]=normal (geom1->geom2), frame[3:6]=t1, frame[6:9]=t2
                fr = np.asarray(co.frame, dtype=float).reshape(3, 3)
                # Force on geom2 in world frame is fr.T @ f6[:3]
                fw_on_g2 = fr.T @ f6[:3]
                fx_on_card = float(fw_on_g2[0]) if c1 >= 0 else float(-fw_on_g2[0])
                if ci == 4:
                    top_f += fn
                    top_fx += fx_on_card
                    top_n += 1
                else:
                    other_n += 1
        return {
            'top_force_N': top_f,
            'top_fx_N': top_fx,
            'top_contacts': top_n,
            'other_contacts': other_n,
            'edge_contacts': edge_n,
            'layer_loads_N': loads,
        }
    recs = h.contact_records()
    s0_arr = recs['shape0']
    s1_arr = recs['shape1']
    f_arr = recs['force_on_shape0_world_N']
    n_arr = recs['normal_world']
    for k in range(len(s0_arr)):
        s0, s1 = int(s0_arr[k]), int(s1_arr[k])
        c0 = h.card_shape_map.get(s0, -1)
        c1 = h.card_shape_map.get(s1, -1)
        if c0 < 0 and c1 < 0:
            continue
        fvec = np.asarray(f_arr[k], dtype=float)
        nvec = np.asarray(n_arr[k], dtype=float)
        fn = abs(float(np.dot(fvec, nvec)))
        if fn < 1e-6:
            continue
        if c0 >= 0 and c1 >= 0:
            lo, hi = (c0, c1) if c0 < c1 else (c1, c0)
            if hi == lo + 1:
                loads[lo] += fn
            if 'edge' in h.slabels[s0] or 'edge' in h.slabels[s1]:
                edge_n += 1
        elif (c0 >= 0 and s1 in h.hand_shapes) or (c1 >= 0 and s0 in h.hand_shapes):
            ci = c0 if c0 >= 0 else c1
            # force on card along +X
            fx_on_card = float(fvec[0]) if c0 >= 0 else float(-fvec[0])
            if ci == 4:
                top_f += fn
                top_fx += fx_on_card
                top_n += 1
            else:
                other_n += 1
    return {
        'top_force_N': top_f,
        'top_fx_N': top_fx,
        'top_contacts': top_n,
        'other_contacts': other_n,
        'edge_contacts': edge_n,
        'layer_loads_N': loads,
    }


def evaluate_card19(times, poses_seq, init_poses, top_c_seq, other_c_seq, edge_c_seq):
    """Exact verification metrics matching scripts/nov20/verify19.py."""
    p = np.asarray(poses_seq, dtype=float)  # (T, 5, 7)
    init = np.asarray(init_poses, dtype=float)  # (5, 7)
    times = np.asarray(times, dtype=float)
    top_c = np.asarray(top_c_seq, dtype=int)
    other_c = np.asarray(other_c_seq, dtype=int)
    edge_c = np.asarray(edge_c_seq, dtype=int)

    finite = bool(np.isfinite(p).all())
    delta = p[:, :, :3] - init[None, :, :3]
    d_mm = np.linalg.norm(delta, axis=-1) * 1000.0
    rel_mm = float(1000.0 * (delta[-1, 4, 0] - delta[-1, 3, 0]))

    max_corner_mm = []
    for i in range(CARD_COUNT):
        rot_t = R.from_quat(p[:, i, 3:]).as_matrix()
        pts_t = np.einsum('tij,vj->tvi', rot_t, CARD_CORNERS) + p[:, i, None, :3]
        pts_0 = R.from_quat(init[i, 3:]).apply(CARD_CORNERS) + init[i, :3]
        max_corner_mm.append(float(1000.0 * np.linalg.norm(pts_t - pts_0[None, :, :], axis=2).max()))

    # Final 0.25 s completely hand-free
    t_end = float(times[-1])
    tail_mask = times >= (t_end - 0.25 - 1e-9)
    final_hand_free = bool(np.all(top_c[tail_mask] == 0) and np.all(other_c[tail_mask] == 0))

    # Edge separation at final frame
    tipx = [R.from_quat(q[3:]).apply(CARD_CORNERS)[:, 0] + q[0] for q in p[-1]]
    edge_sep_mm = float((tipx[-1].min() - max(a.max() for a in tipx[:-1])) * 1000.0)

    top_touched = bool((top_c > 0).any())
    other_hand_steps = int((other_c > 0).sum())
    final_x_mm = (delta[-1, :, 0] * 1000.0).tolist()
    max_com_mm = d_mm.max(axis=0).tolist()

    success = bool(
        finite
        and rel_mm >= 30.0
        and final_x_mm[4] >= 30.0
        and max(max_corner_mm[:4]) <= 5.0
        and top_touched
        and final_hand_free
    )
    return {
        'finite': finite,
        'duration_s': t_end,
        'final_x_mm': final_x_mm,
        'max_com_mm': max_com_mm,
        'max_corner_mm': max_corner_mm,
        'relative_mm': rel_mm,
        'edge_separation_mm': edge_sep_mm,
        'top_touched': top_touched,
        'other_hand_steps': other_hand_steps,
        'card_edge_contact_steps': int((edge_c > 0).sum()),
        'final_hand_free': final_hand_free,
        'success': success,
    }

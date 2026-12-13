"""AX50 v3 hand + original scene-09 stones (unchanged geometry/mass/friction).

Object subtree is extracted from outputs/nov20/stack09/stack09.xml (legacy
hand_111 body, actuators, hand meshes and pair list removed). The original pair
list gives every stone contact friction (.9,.9,.003,1e-4,1e-4), solref (.009,1);
we re-apply exactly these values to every rigid contact touching a stone geom
(scene-local hook after contact conversion). Soft (index pad) contacts with the
stones use shape mu 0.9 (original sliding coefficient). Stones are free bodies,
no drive, no weld, no external force.
"""
from pathlib import Path
from types import MethodType
import os, sys, json
import xml.etree.ElementTree as ET

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file())
sys.path.insert(0, str(ROOT / 'scripts/nov20/ax50_handle13'))
sys.path.insert(0, str(ROOT / 'scripts/nov20/ax50_pebble07'))
from handle_runtime import damped_adapter, newton, np, wp  # noqa: E402
from mujoco_warp._src import types as mjw_types  # noqa: E402

SRC_XML = ROOT / 'outputs/nov20/stack09/stack09.xml'
OUT = ROOT / 'outputs/nov20/ax50_stack09'
OBJECT_XML = OUT / 'object.xml'
UP0 = np.array([-.093, .003, .0314]); LOW0 = np.array([-.102, .034, .0131])


def short(x):
    return str(x).rsplit('/', 1)[-1]


def clean_xml(src=SRC_XML, dst=OBJECT_XML):
    tree = ET.parse(src); r = tree.getroot()
    for tag in ('actuator', 'contact'):
        e = r.find(tag)
        if e is not None: r.remove(e)
    w = r.find('worldbody')
    for b in list(w):
        if b.tag == 'body' and b.get('name') not in ('upper', 'lower'): w.remove(b)
    a = r.find('asset')
    for m in list(a):
        if m.get('name') not in ('upper_hull', 'lower_hull'): a.remove(m)
    dst.parent.mkdir(parents=True, exist_ok=True); tree.write(dst)
    return dst


@wp.kernel
def stone_pairs(nacon: wp.array(dtype=wp.int32), geom: wp.array(dtype=wp.vec2i),
                friction: wp.array(dtype=mjw_types.vec5f), solref: wp.array(dtype=wp.vec2),
                is_stone: wp.array(dtype=wp.int32), fr: mjw_types.vec5f, sr: wp.vec2):
    i = wp.tid()
    if i >= nacon[0]:
        return
    if is_stone[geom[i][0]] != 0 or is_stone[geom[i][1]] != 0:
        friction[i] = fr
        solref[i] = sr


class StackRuntime(damped_adapter.AX50BrushRuntime):
    def __init__(self, *a, soft_ke=1125., soft_kd=.5, **k):
        clean_xml()
        super().__init__(*a, **k)
        self._install_pairs()
        # Reuse scene-07 soft-contact conditioning (dedup coincident endpoint records,
        # penalty 1125 N/m, kd .5) for pad<->upper-stone contacts only.
        self.item = self.upper
        from stable_soft_contact import install
        install(self, ke=soft_ke, kd=soft_kd)

    def _add_brush(self, b):
        b.default_joint_cfg.target_ke = 0.; b.default_joint_cfg.target_kd = 0.
        from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
        if isinstance(b._shape_collision_filter_pairs, list):
            old = list(b._shape_collision_filter_pairs); b._shape_collision_filter_pairs = _BuilderShapeCollisionFilterPairs()
            for p in old: b._shape_collision_filter_pairs.append(p)
        b.add_mjcf(str(OBJECT_XML), collapse_fixed_joints=False)
        self.prop_body_count = b.body_count - self.hand_body_count
        names = [short(n) for n in b.body_label]
        self.upper = names.index('upper'); self.lower = names.index('lower')
        self.object_bodies = [self.upper, self.lower]
        self.prop_dof_start = self.hand_dof_count
        for d in range(self.prop_dof_start, b.joint_dof_count):
            b.joint_target_mode[d] = newton.JointTargetMode.NONE; b.joint_target_ke[d] = 0.; b.joint_target_kd[d] = 0.

    def _build(self, *args):
        super()._build(*args)
        m = self.model
        self.vbd.extra_palm_shapes = [i for i, n in enumerate(m.shape_label) if str(n).endswith(('/link_2_0/palm_tile_12', '/link_2_0/palm_tile_14'))]
        sb = m.shape_body.numpy(); mu = m.shape_material_mu.numpy()
        for i, b_ in enumerate(sb):
            if int(b_) in (self.upper, self.lower): mu[i] = .9
        m.shape_material_mu.assign(mu)

    def _install_pairs(self):
        s = self.rigid; mjm = s.mj_model; ng = int(mjm.ngeom)
        g2s = s.mjc_geom_to_newton_shape.numpy().reshape(-1); sb = self.model.shape_body.numpy()
        flag = np.zeros(ng, np.int32)
        for g, sh in enumerate(g2s):
            if sh >= 0 and int(sb[int(sh)]) in (self.upper, self.lower): flag[g] = 1
        self.stone_geom_count = int(flag.sum())
        arr = wp.array(flag, dtype=wp.int32, device=self.model.device)
        fr = mjw_types.vec5f(.9, .9, .003, .0001, .0001); sr = wp.vec2(.009, 1.)
        orig = s._convert_contacts_to_mjwarp

        def conv(self_, nm, st, c):
            orig(nm, st, c)
            wp.launch(stone_pairs, dim=self_.mjw_data.naconmax, inputs=[self_.mjw_data.nacon, self_.mjw_data.contact.geom,
                      self_.mjw_data.contact.friction, self_.mjw_data.contact.solref, arr, fr, sr], device=nm.device)
        s._convert_contacts_to_mjwarp = MethodType(conv, s)
        self._advance_graph = None


if __name__ == '__main__':
    # Object-only settle: hand parked far away. Not a task result.
    h = StackRuntime(side='left', wrist='six_axis', position=(.25, .25, .35), gravity=(0, 0, -9.81))
    q0 = h.state.body_q.numpy()[h.object_bodies].copy()
    import time; t0 = time.time(); h.advance(.3, dt=.000125); el = time.time() - t0
    q1 = h.state.body_q.numpy()[h.object_bodies]
    res = dict(scope='object settle 0.3 s, hand far; not task acceptance', wall_s=el,
               mass_g=(1000 * h.model.body_mass.numpy()[h.object_bodies]).tolist(),
               stone_geoms=h.stone_geom_count, start=q0.tolist(), end=q1.tolist(),
               disp_mm=(1000 * np.linalg.norm(q1[:, :3] - q0[:, :3], axis=1)).tolist(),
               finite=bool(np.isfinite(q1).all()), action_names=h.action_names,
               lower=h.action_lower.tolist(), upper=h.action_upper.tolist())
    (OUT / 'smoke.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res))

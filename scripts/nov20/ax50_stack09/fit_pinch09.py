"""CPU FK plan: thumb(link_1_2)/index(link_2_3) antipodal pinch across the
upper stone's two long parallel side faces (local +-y, ~11.7 mm apart at the
chosen height). Planning only; physics decides contact."""
from pathlib import Path
import json, sys
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/unpack_ax50.py').is_file()); OUT = ROOT / 'outputs/nov20/ax50_stack09'
m = mj.MjModel.from_binary_path(str(ROOT / 'outputs/nov20/ax50_keys17/left_ik.mjb')); d = mj.MjData(m)
ids = [next(i for i in range(m.nbody) if m.body(i).name.endswith(n)) for n in ['link_1_2', 'link_2_3']]
slots = np.array([0, 1, 2, 3, 16, 17, 18, 19, 20])
names = [m.joint(int(i)).name.split('_Joints_')[-1] for i in slots]
points = [np.array([0, .0036, .0235]), np.array([0, .0031, .0195])]
normals = np.array([[0, .0036, .0025], [0, .0031, .00125]]); normals /= np.linalg.norm(normals, axis=1)[:, None]
lo = m.jnt_range[slots, 0] + .05; hi = m.jnt_range[slots, 1] - .05
seed = np.clip(np.array([.67, .05, .05, 1.15, .9, .155, -1.45, .41, .12]), lo, hi)


def fk(x):
    d.qpos[:] = 0; d.qpos[slots] = x; mj.mj_kinematics(m, d)
    p = np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ v for b, v in zip(ids, points)])
    n = np.array([d.xmat[b].reshape(3, 3) @ v for b, v in zip(ids, normals)])
    return p, n


def solve(gap, axis_ref=None, mid_ref=None, x0=seed, wn=2.):
    def err(x):
        p, n = fk(x); dl = p[1] - p[0]; L = np.linalg.norm(dl); a = dl / L
        e = [(L - gap) * 1000, (n[0] - a) * wn, (n[1] + a) * wn, (x - seed) * .1]
        if axis_ref is not None: e.append((a - axis_ref) * 20)
        if mid_ref is not None: e.append((p.mean(0) - mid_ref) * 300)
        return np.concatenate([np.atleast_1d(v) for v in e])
    r = least_squares(err, x0, bounds=(lo, hi), max_nfev=800)
    p, n = fk(r.x); return r.x, p


gap_close = float(sys.argv[1]) if len(sys.argv) > 1 else .0095
gap_open = float(sys.argv[2]) if len(sys.argv) > 2 else .022
zc = float(sys.argv[3]) if len(sys.argv) > 3 else .0325
tilt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0   # rotate hand about pinch axis (rad)
xc, pc = solve(gap_close)
axis = (pc[1] - pc[0]) / np.linalg.norm(pc[1] - pc[0]); mid = pc.mean(0)
xo, po = solve(gap_open, axis, mid, xc)
xt, pt = solve(.0118, axis, mid, xc)  # nominal touch width
# world: thumb->index axis along stone local +y (yaw .2), approach downward
yaw = .2; wa = np.array([-np.sin(yaw), np.cos(yaw), 0.])
approach = mid - np.array([0, 0, .3]); approach -= axis * (axis @ approach); approach /= np.linalg.norm(approach)
rot, _ = R.align_vectors(np.array([wa, [0, 0, -1]]), np.array([axis, approach]))
rot = R.from_rotvec(wa * tilt) * rot
center = np.array([-.093, .003, zc])
mount = center - rot.apply(mid)
q = lambda x: dict(zip(names, map(float, x)))
res = dict(scope='CPU FK plan only; no collision/grasp validation', joint_names=names,
           close=q(xc), open=q(xo), touch=q(xt), position=mount.tolist(), orientation=rot.as_quat().tolist(),
           gap_close_mm=float(np.linalg.norm(pc[1] - pc[0]) * 1000), gap_open_mm=float(np.linalg.norm(po[1] - po[0]) * 1000),
           mid_shift_open_mm=float(np.linalg.norm(po.mean(0) - mid) * 1000),
           axis_err_open=float(np.linalg.norm((po[1] - po[0]) / np.linalg.norm(po[1] - po[0]) - axis)),
           tips_world_close=[(center + rot.apply(p - mid)).tolist() for p in pc],
           tips_world_open=[(center + rot.apply(p - mid)).tolist() for p in po],
           center=center.tolist(), tilt=tilt)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'plan.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

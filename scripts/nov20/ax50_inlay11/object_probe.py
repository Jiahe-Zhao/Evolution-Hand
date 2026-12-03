"""Pure-object GPU verification of Scene 11 stone flake inlay (aligned / reverse / rim)."""
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from inlay_runtime import clean_inlay_xml, OUT_DIR, SLOT_XY, SLOT_YAW, OUTLINE
import newton

def world_pt(p):
    c, s = np.cos(SLOT_YAW), np.sin(SLOT_YAW)
    return SLOT_XY + np.array([[c, -s], [s, c]]) @ np.asarray(p)

def run_probe(mode: str):
    pos = np.array([SLOT_XY[0], SLOT_XY[1], 0.039], dtype=float)
    yaw = SLOT_YAW + (np.pi if mode == "reverse" else 0.0)
    if mode == "rim":
        pos[:2] = world_pt([-0.022, 0.0])
    xml_path = OUT_DIR / f"probe_{mode}.xml"
    clean_inlay_xml(dst=xml_path, item_pos=pos, item_yaw=yaw)

    b = newton.ModelBuilder()
    b.add_mjcf(str(xml_path), collapse_fixed_joints=False)
    m = b.finalize(device="cuda:0")
    s0, s1 = m.state(), m.state()
    newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
    solver = newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=False, iterations=50, nconmax=128)
    ct = m.control()
    ix = [k.rsplit("/", 1)[-1] for k in m.body_label].index("item")

    dt = 1.0 / 240.0
    streak = 0
    best = 0
    ang = depth = xy_err = 0.0
    finite = True
    for step in range(720):
        s0.clear_forces()
        solver.step(s0, s1, ct, None, dt)
        s0, s1 = s1, s0
        pose = s0.body_q.numpy()[ix]
        if not np.isfinite(pose).all():
            finite = False
            break
        rot = R.from_quat(pose[3:])
        ang = float(np.rad2deg((R.from_euler("z", SLOT_YAW).inv() * rot).magnitude()))
        pts = rot.apply(np.c_[OUTLINE, np.full(5, -0.004)]) + pose[:3]
        depth = float((0.029 - max(pts[:, 2])) * 1000.0)
        xy_err = float(np.linalg.norm(pose[:2] - SLOT_XY) * 1000.0)
        seat = (ang <= 10.0) and (4.8 <= depth <= 6.5) and (xy_err < 2.0)
        streak = streak + 1 if seat else 0
        best = max(best, streak)

    res = {
        "mode": mode,
        "finite": finite,
        "end_angle_deg": round(ang, 3),
        "end_depth_mm": round(depth, 3),
        "end_xy_err_mm": round(xy_err, 3),
        "seated_s": round(best / 240.0, 3),
    }
    print("PROBE:", json.dumps(res), flush=True)
    return res

out = {m: run_probe(m) for m in ("aligned", "reverse", "rim")}
assert out["aligned"]["finite"] and out["aligned"]["end_angle_deg"] <= 10.0 and out["aligned"]["end_depth_mm"] >= 4.8 and out["aligned"]["seated_s"] >= 0.5
assert out["reverse"]["finite"] and out["reverse"]["end_depth_mm"] < 0.0 and out["reverse"]["seated_s"] == 0.0
assert out["rim"]["finite"] and out["rim"]["end_depth_mm"] < 4.8 and out["rim"]["seated_s"] == 0.0
(OUT_DIR / "object_probe.json").write_text(json.dumps(out, indent=2))
print("ALL_INLAY11_PROBES_PASSED")

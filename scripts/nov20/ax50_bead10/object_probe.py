"""Pure-object GPU verification of Scene 10 bead threading (aligned / guide0 / guide35)."""
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from bead_runtime import clean_bead_xml, measure, OUT_DIR, ROD_XY, ZT, H
import newton

def run_probe(mode: str):
    ang_deg = 0.0 if mode in ("aligned", "guide0") else 35.0
    fixture = mode.startswith("guide")
    rr = R.from_euler("y", ang_deg, degrees=True)
    center = np.r_[ROD_XY, ZT + 0.0002] - rr.apply([0.0, 0.0, -H])
    xml_path = OUT_DIR / f"probe_{mode}.xml"
    clean_bead_xml(dst=xml_path, bead_pos=center, bead_quat_xyzw=rr.as_quat())

    b = newton.ModelBuilder()
    b.add_mjcf(str(xml_path), collapse_fixed_joints=False)
    m = b.finalize(device="cuda:0")
    s0, s1 = m.state(), m.state()
    newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
    solver = newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=False, iterations=60, nconmax=128)
    ct = m.control()
    idx = [k.rsplit("/", 1)[-1] for k in m.body_label].index("bead")

    steps = 1440 if fixture else 360
    substeps = 4 if fixture else 1
    dt = 1.0 / (960.0 if fixture else 240.0)
    prev = rr
    poses = []
    for t in range(steps):
        for sub in range(substeps):
            s0.clear_forces()
            if fixture:
                pose0 = s0.body_q.numpy()[idx]
                cur_r = R.from_quat(pose0[3:])
                err = (rr * cur_r.inv()).as_rotvec()
                vel = np.zeros(3) if (t == 0 and sub == 0) else (cur_r * prev.inv()).as_rotvec() * 960.0
                prev = cur_r
                tau = np.clip(0.009 * err - 0.000025 * vel, -0.00065, 0.00065)
                f = np.zeros((m.body_count, 6), np.float32)
                f[idx, 3:] = tau
                s0.body_f.assign(f)
            solver.step(s0, s1, ct, None, dt)
            s0, s1 = s1, s0
        poses.append(s0.body_q.numpy()[idx].copy())
    poses = np.array(poses)
    dep, gap, tilt = measure(poses[-1])
    drift = float(np.linalg.norm(poses[-120:, :3] - poses[-120, :3], axis=1).max() * 1000.0)
    res = {
        "mode": mode,
        "finite": bool(np.isfinite(poses).all()),
        "end_depth_mm": round(dep, 3),
        "end_gap_mm": round(gap, 3),
        "end_tilt_deg": round(tilt, 3),
        "last_05s_drift_mm": round(drift, 3),
    }
    print("PROBE:", json.dumps(res), flush=True)
    return res

out = {m: run_probe(m) for m in ("aligned", "guide0", "guide35")}
assert out["aligned"]["finite"] and out["aligned"]["end_depth_mm"] >= 10.0
assert out["guide0"]["finite"] and out["guide0"]["end_depth_mm"] >= 10.0
assert out["guide35"]["finite"] and out["guide35"]["end_depth_mm"] < 10.0 and out["guide35"]["last_05s_drift_mm"] < 0.5
(OUT_DIR / "object_probe.json").write_text(json.dumps(out, indent=2))
print("ALL_BEAD10_PROBES_PASSED")

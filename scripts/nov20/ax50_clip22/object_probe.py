"""Pure-object GPU verification of Scene 22 dual-ear clip (none / left / right / both)."""
import json
import numpy as np
import warp as wp
from clip_runtime import clean_clip_xml, CLEAN_XML, OUT_DIR, PLUG_ORIGIN
import newton

clean_clip_xml()
smooth = lambda u: float(np.clip(u, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(u, 0.0, 1.0)))

def run_mode(mode: str):
    b = newton.ModelBuilder()
    b.default_joint_cfg.target_ke = 0.0
    b.default_joint_cfg.target_kd = 0.0
    b.add_mjcf(str(CLEAN_XML), collapse_fixed_joints=False)
    jnames = [n.rsplit("/", 1)[-1] for n in b.joint_label]
    bnames = [n.rsplit("/", 1)[-1] for n in b.body_label]
    i_plug = bnames.index("plug")
    jq_plug = b.joint_q_start[jnames.index("plugfree")]
    je = [b.joint_q_start[jnames.index("travel0")], b.joint_q_start[jnames.index("travel1")]]
    ke = [b.joint_qd_start[jnames.index("travel0")], b.joint_qd_start[jnames.index("travel1")]]
    for k in ke:
        b.joint_target_ke[k] = 0.0
        b.joint_target_kd[k] = 0.0
    m = b.finalize(device="cuda:0")
    s0, s1 = m.state(), m.state()
    newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
    solver = newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=False, iterations=60, nconmax=256)
    ct = m.control()

    dt = 1.0 / 960.0
    rows = []
    for step in range(1850):
        T = step * dt
        q = s0.joint_q.numpy()
        f = np.zeros(m.joint_dof_count, np.float32)
        for i in range(2):
            qi = q[je[i]]
            f[ke[i]] = -90.0 * qi - 4000.0 * (qi - np.clip(qi, 0.0, 0.0038))
        if mode in ("left", "both"):
            f[ke[0]] += 0.30 * smooth(T / 0.24) * (1.0 - smooth((T - 1.48) / 0.14))
        if mode in ("right", "both"):
            f[ke[1]] += 0.30 * smooth(T / 0.24) * (1.0 - smooth((T - 1.48) / 0.14))
        s0.clear_forces()
        ext = np.zeros((m.body_count, 6), np.float32)
        ext[i_plug, 2] = 0.50 * smooth((T - 0.40) / 0.18) * (1.0 - smooth((T - 1.28) / 0.14))
        s0.body_f.assign(ext)
        ct.joint_f.assign(f)
        solver.step(s0, s1, ct, None, dt)
        s0, s1 = s1, s0
        qn = s0.joint_q.numpy()
        pull_mm = float((qn[jq_plug + 2] - PLUG_ORIGIN[2]) * 1000.0)
        L_mm = float(qn[je[0]] * 1000.0)
        R_mm = float(qn[je[1]] * 1000.0)
        rows.append([T, pull_mm, L_mm, R_mm])
        if mode == "both" and pull_mm >= 20.0:
            break
    arr = np.array(rows)
    res = {
        "mode": mode,
        "max_pull_mm": round(float(arr[:, 1].max()), 3),
        "end_pull_mm": round(float(arr[-1, 1]), 3),
        "max_L_mm": round(float(arr[:, 2].max()), 3),
        "max_R_mm": round(float(arr[:, 3].max()), 3),
        "end_L_mm": round(float(arr[-1, 2]), 3),
        "end_R_mm": round(float(arr[-1, 3]), 3),
        "finite": bool(np.isfinite(arr).all()),
    }
    print("PROBE:", json.dumps(res), flush=True)
    return res

out = {m: run_mode(m) for m in ("none", "left", "right", "both")}
assert out["none"]["max_pull_mm"] < 2.0 and abs(out["none"]["end_L_mm"]) < 0.2 and abs(out["none"]["end_R_mm"]) < 0.2
assert out["left"]["max_pull_mm"] < 2.0 and out["left"]["max_L_mm"] > 2.05 and out["left"]["max_R_mm"] < 2.05
assert out["right"]["max_pull_mm"] < 2.0 and out["right"]["max_R_mm"] > 2.05 and out["right"]["max_L_mm"] < 2.05
assert out["both"]["end_pull_mm"] >= 20.0
(OUT_DIR / "object_probe.json").write_text(json.dumps(out, indent=2))
print("ALL_OBJECT_PROBES_PASSED")

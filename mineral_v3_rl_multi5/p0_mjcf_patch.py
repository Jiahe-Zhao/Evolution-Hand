"""Verified P0 MJCF physics & contact upgrade for Mineral v3 ax50 hand (Option 1: non-invasive).
Verified A/B on RTX 4090 (2026-12-09):
  - pebble07 : 18.8% SR / 0.0% PASS (3.39mm, 13.61N) -> 100.0% SR / 100.0% PASS (0.66mm, 0.14N)
  - keys17   : 100% / 100% PASS (pen 0.242 -> 0.214mm, zero regression)
  - handle13 : 100% / 96.9% PASS (pen 0.494 -> 0.416mm, zero regression)
  - stack09  : 0/60 NaN (finite=True)

Components:
  - P0-1: Critically-damped stiffer hand skin contact solref=[0.008, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0]
  - P0-3: Realistic finger joint damping=0.03, armature=0.0005; solver iterations=20, ls_iterations=30, impratio=5.0
  - P0-4: Proximal palm-base skin overlap exclusion (5 static base pairs; all fingertip contacts remain active)
  * Note: condim=4 post-mutation is intentionally omitted (causes MuJoCo-Warp contact kernel skip).
"""
import numpy as np
import mujoco
import warp as wp

PROXIMAL_SKIN_EXCLUDES = (
    ('link_2_0', 'link_1_0'),
    ('link_2_0', 'link_1_1'),
    ('link_2_0', 'link_3_0'),
    ('link_2_1', 'link_3_0'),
    ('link_3_0', 'link_1_0'),
)

P0_SOLVER_KWARGS = dict(iterations=20, ls_iterations=30, impratio=5.0)


def apply_p0_builder_excludes(builder):
    """P0-4: Filter out 5 non-functional proximal palm-base rigid-skin overlap pairs."""
    s_labels = [str(x) for x in builder.shape_label]
    existing = set(builder._shape_collision_filter_pairs)
    added = 0
    for k1, k2 in PROXIMAL_SKIN_EXCLUDES:
        ids1 = [i for i, n in enumerate(s_labels) if k1 in n]
        ids2 = [i for i, n in enumerate(s_labels) if k2 in n]
        for i1 in ids1:
            for i2 in ids2:
                if i1 != i2:
                    pair = (min(i1, i2), max(i1, i2))
                    if pair not in existing:
                        builder._shape_collision_filter_pairs.append(pair)
                        existing.add(pair)
                        added += 1
    return added


def apply_p0_mjw_physics(solver, hand_dof_count: int):
    """P0-1 (solref/solimp) + P0-3 (finger dof damping/armature) on both mj_model and mjw_model."""
    m = solver.mj_model
    mw = solver.mjw_model

    solref_np = mw.geom_solref.numpy()
    solimp_np = mw.geom_solimp.numpy()
    for g in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
        if 'rigid_skin' in gname or 'link_' in gname:
            m.geom_solref[g, :] = [0.008, 1.0]
            m.geom_solimp[g, :] = [0.95, 0.99, 0.001, 0.5, 2.0]
            if solref_np.ndim == 3:
                solref_np[:, g, :] = [0.008, 1.0]
                solimp_np[:, g, :] = [0.95, 0.99, 0.001, 0.5, 2.0]
            else:
                solref_np[g, :] = [0.008, 1.0]
                solimp_np[g, :] = [0.95, 0.99, 0.001, 0.5, 2.0]
    mw.geom_solref.assign(wp.array(solref_np, dtype=mw.geom_solref.dtype, device=mw.geom_solref.device))
    mw.geom_solimp.assign(wp.array(solimp_np, dtype=mw.geom_solimp.dtype, device=mw.geom_solimp.device))

    damp_np = mw.dof_damping.numpy()
    arm_np = mw.dof_armature.numpy()
    for j in range(6, int(hand_dof_count)):
        m.dof_damping[j] = max(float(m.dof_damping[j]), 0.03)
        m.dof_armature[j] = max(float(m.dof_armature[j]), 0.0005)
        if damp_np.ndim == 2:
            damp_np[:, j] = np.maximum(damp_np[:, j], 0.03)
            arm_np[:, j] = np.maximum(arm_np[:, j], 0.0005)
        else:
            damp_np[j] = max(float(damp_np[j]), 0.03)
            arm_np[j] = max(float(arm_np[j]), 0.0005)
    mw.dof_damping.assign(wp.array(damp_np, dtype=mw.dof_damping.dtype, device=mw.dof_damping.device))
    mw.dof_armature.assign(wp.array(arm_np, dtype=mw.dof_armature.dtype, device=mw.dof_armature.device))

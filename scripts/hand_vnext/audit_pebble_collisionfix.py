"""Independent audit of recorded Mineral v3 collisionfix transfer runs.

Reads only the CSV, NPZ and result JSON written by ``run_mineral_v3_grasp.py``.
It does not import the run script, build a hand, or step physics: every number
is recomputed from the recorded log.

Checks mirror ``scripts/rigid_pebble/audit_transfer.py`` and add the
collisionfix requirements: logged support removal, bilateral finger force,
stationary hold, 50 mm carry, placement/release/retraction, substep penetration
and finite state.  Missing phases are reported explicitly rather than inferred
from the run's own ``passed`` flag.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/hand_vnext_20261205/mineral_v3_grasp"
sys.path.insert(0, str(ROOT / "scripts/rigid_pebble"))
from hold_safety import StoneClearance  # noqa: E402

PENETRATION_GATE_MM = 0.8
CONTACT_FORCE_GATE_N = 1.0
STATIONARY_HOLD_GATE_S = 10.0
CARRY_GATE_MM = 50.0
GOAL_CENTER_TOL_MM = 5.0
FOOTPRINT_TOL_MM = 15.0
RELEASE_FORCE_GATE_N = 0.02
SUPPORT_GATE_N = 0.25
WITHDRAWAL_GATE_MM = 20.0
SETTLE_SPEED_GATE_M_S = 0.003
TAIL_S = 0.99
STAGES = ("carry", "lower", "release", "retract", "settle")


def _num(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _opt_num(value):
    return None if value is None else _num(value)


def _bool(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def _label(value):
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode()
    return str(value).split("/")[-1]


def _longest_run(mask):
    best = current = 0
    for flag in mask:
        current = current + 1 if bool(flag) else 0
        best = max(best, current)
    return best


def _ordered_stage_index(phase):
    """First frame of each stage, searched in order after the previous stage.

    The initial pre-grasp ``settle`` is ignored because ``settle`` is only
    searched after ``retract``.
    """
    found = {}
    cursor = -1
    for name in STAGES:
        if cursor is None:
            found[name] = None
            continue
        hits = np.flatnonzero(phase[cursor + 1 :] == name)
        if hits.size == 0:
            found[name] = None
            cursor = None
        else:
            cursor = cursor + 1 + int(hits[0])
            found[name] = cursor
    return found


def _missing_inputs(paths):
    return [str(path) for path in paths if not path.is_file()]


def _failed_result(tag, side, error, missing_inputs=None):
    return {
        "tag": tag,
        "side": side,
        "passed": False,
        "error": error,
        "missing_inputs": missing_inputs or [],
        "checks": {"inputs_present": False},
        "missing_phases": list(STAGES),
    }


def audit_tag(tag, side, out_dir):
    result_path = out_dir / f"{tag}_result.json"
    csv_path = out_dir / f"{tag}.csv"
    npz_path = out_dir / f"{tag}.npz"
    absent = _missing_inputs((result_path, csv_path, npz_path))
    if absent:
        return _failed_result(tag, side, "missing input files", absent)

    result = json.loads(result_path.read_text())
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return _failed_result(tag, side, "empty CSV log")

    with np.load(npz_path) as archive:
        arrays = {key: archive[key] for key in archive.files}

    labels = [_label(name) for name in arrays["body_names"]]
    if "item" not in labels:
        return _failed_result(tag, side, "item body missing from NPZ body_names")
    item = labels.index("item")
    poses_all = arrays["body_q"][:, item]
    time_all = np.asarray(arrays["time"], dtype=float)
    phase_npz = np.asarray([str(value) for value in arrays["phase"]])

    frame_count = min(
        len(rows), len(time_all), len(poses_all), len(phase_npz)
    )
    inputs_consistent = frame_count == len(rows) == len(time_all) == len(poses_all) == len(phase_npz)
    rows = rows[:frame_count]
    time = time_all[:frame_count]
    poses = poses_all[:frame_count]
    phase = np.asarray([row["phase"] for row in rows])
    if not np.array_equal(phase, phase_npz[:frame_count]):
        inputs_consistent = False

    text_columns = {"phase", "self_contact_pair"}
    cols = {}
    for key in rows[0]:
        if key in text_columns:
            continue
        values = [row[key] for row in rows]
        try:
            cols[key] = np.asarray([float(value) for value in values])
        except ValueError:
            cols[key] = np.asarray([_bool(value) for value in values])

    control_dt = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    if not np.isfinite(control_dt) or control_dt <= 0:
        control_dt = 0.01

    initial = np.asarray(
        result.get("initial_object_pose_xyzw", poses[0]), dtype=float
    )
    if initial.shape != (7,):
        initial = poses[0].copy()
    goal = np.asarray(
        result.get("goal_xy_m", initial[:2] + [0.05, 0.0]), dtype=float
    )

    xml_value = result.get("object_xml")
    clearance = None
    final_vertices = None
    if xml_value:
        xml_path = Path(xml_value)
        if not xml_path.is_absolute():
            xml_path = ROOT / xml_path
        if xml_path.is_file():
            clearance = StoneClearance(xml_path)
    if clearance is not None:
        gap = np.asarray([clearance.mm(pose) for pose in poses], dtype=float)
        final_vertices = (
            Rotation.from_quat(poses[-1, 3:]).apply(clearance.vertices)
            + poses[-1, :3]
        )
    else:
        gap = cols["bottom_clearance_mm"].copy()

    finite_state = bool(
        all(np.isfinite(arrays[key]).all() for key in ("body_q", "joint_q", "target"))
        and all(np.isfinite(value).all() for value in cols.values())
        and all(
            np.isfinite(arrays[key]).all()
            for key in arrays
            if key.startswith("substep_")
        )
    )

    substep_pen = (
        float(np.max(arrays["substep_max_penetration_mm"]))
        if arrays["substep_max_penetration_mm"].size
        else 0.0
    )
    sampled_pen = float(np.max(cols["max_target_overlap_mm"]))
    substep_self = (
        float(np.max(arrays["substep_self_force_N"]))
        if arrays["substep_self_force_N"].size
        else 0.0
    )
    substep_env = (
        float(np.max(arrays["substep_hand_environment_N"]))
        if arrays["substep_hand_environment_N"].size
        else 0.0
    )
    max_self = max(substep_self, float(np.max(cols["self_contact_peak_N"])))
    max_env = max(substep_env, float(np.max(cols["hand_environment_peak_N"])))

    stage_index = _ordered_stage_index(phase)
    missing_phases = [name for name in STAGES if stage_index[name] is None]
    all_phases = not missing_phases
    stage_first_time_s = {
        name: (float(time[index]) if index is not None else None)
        for name, index in stage_index.items()
    }
    phase_counts = {
        str(name): int(np.sum(phase == name)) for name in sorted(set(phase))
    }

    support = cols["external_support_normal_N"]
    thumb = cols["thumb_N"]
    index = cols["index_N"]
    other = cols["other_hand_N"]
    lift = cols["lift_mm"]
    speed = cols["item_speed_m_s"]
    withdrawal = cols["withdrawal_mm"]
    inside_goal_csv = cols["inside_goal"]
    wrist_frozen = cols["wrist_frozen"]

    carry = phase == "carry"
    carry_any = bool(carry.any())
    carry_duration = float(carry.sum() * control_dt)
    carry_off_table = bool(
        carry_any
        and np.all(gap[carry] > 0.0)
        and np.all(support[carry] < RELEASE_FORCE_GATE_N)
    )
    carry_gap_min = float(np.min(gap[carry])) if carry_any else None
    carry_support_max = float(np.max(support[carry])) if carry_any else None
    carry_thumb_min = float(np.min(thumb[carry])) if carry_any else None
    carry_index_min = float(np.min(index[carry])) if carry_any else None
    simultaneous = np.minimum(thumb, index)
    carry_simultaneous_min = (
        float(np.min(simultaneous[carry])) if carry_any else None
    )
    carry_maintain_fraction = (
        float(np.mean(simultaneous[carry] >= 0.525)) if carry_any else None
    )
    bilateral_carry = bool(
        carry_any
        and np.all(thumb[carry] > RELEASE_FORCE_GATE_N)
        and np.all(index[carry] > RELEASE_FORCE_GATE_N)
    )

    qualified = (
        (lift >= 2.0)
        & (gap > 0.0)
        & (support < RELEASE_FORCE_GATE_N)
        & (thumb > RELEASE_FORCE_GATE_N)
        & (index > RELEASE_FORCE_GATE_N)
    )
    support_removed_frames = int(np.sum(qualified))
    support_removed_hold_s = float(_longest_run(qualified) * control_dt)

    freeze_time = result.get("wrist_freeze_time_s")
    if freeze_time is None:
        frozen = wrist_frozen
    else:
        frozen = time > float(freeze_time)
    stationary_mask = qualified & frozen & np.isin(phase, ["stationary_hold", "depth_relief"])
    stationary_hold_s = float(_longest_run(stationary_mask) * control_dt)
    stationary_still_hold_s = float(
        _longest_run(stationary_mask & (speed < SETTLE_SPEED_GATE_M_S))
        * control_dt
    )

    final_dx = float((poses[-1, 0] - initial[0]) * 1000.0)
    final_dy = float((poses[-1, 1] - initial[1]) * 1000.0)
    final_horizontal = float(
        np.linalg.norm(poses[-1, :2] - initial[:2]) * 1000.0
    )
    max_horizontal = float(
        np.max(np.linalg.norm(poses[:, :2] - initial[:2], axis=1)) * 1000.0
    )
    goal_error = float(np.linalg.norm(poses[-1, :2] - goal) * 1000.0)
    carry_50mm = bool(abs(final_dx - CARRY_GATE_MM) < GOAL_CENTER_TOL_MM)

    final_support = float(support[-1])
    final_gap = float(gap[-1])
    final_withdrawal = float(withdrawal[-1])
    final_speed = float(speed[-1])
    final_inside_goal_csv = bool(inside_goal_csv[-1])
    goal_center = bool(goal_error <= GOAL_CENTER_TOL_MM)
    footprint_inside = bool(
        final_vertices is not None
        and np.all(
            np.abs(final_vertices[:, :2] - goal) <= FOOTPRINT_TOL_MM / 1000.0
        )
    )
    placed_on_table = bool(
        final_support > SUPPORT_GATE_N and final_gap < 0.3
    )
    placement_complete = bool(
        stage_index["lower"] is not None
        and goal_center
        and footprint_inside
        and placed_on_table
    )

    tail = time >= time[-1] - TAIL_S
    tail_force_max = float(np.max((thumb + index + other)[tail]))
    tail_support_min = float(np.min(support[tail]))
    tail_withdrawal_min = float(np.min(withdrawal[tail]))
    tail_speed_max = float(np.max(speed[tail]))
    released_tail = bool(
        np.all((thumb + index + other)[tail] < RELEASE_FORCE_GATE_N)
    )
    supported_tail = bool(np.all(support[tail] > SUPPORT_GATE_N))
    withdrawn_tail = bool(np.all(withdrawal[tail] > WITHDRAWAL_GATE_MM))
    settled_tail = bool(np.all(speed[tail] < SETTLE_SPEED_GATE_M_S))
    release_retraction_complete = bool(
        stage_index["release"] is not None
        and stage_index["retract"] is not None
        and stage_index["settle"] is not None
        and released_tail
        and supported_tail
        and withdrawn_tail
        and settled_tail
    )

    completed = bool(result.get("stop") == "transfer_complete" and all_phases)
    clearance_delta = float(np.max(np.abs(gap - cols["bottom_clearance_mm"])))

    checks = {
        "inputs_present": True,
        "inputs_consistent": bool(inputs_consistent),
        "finite_state": finite_state,
        "substep_penetration_le_0p8mm": bool(
            substep_pen <= PENETRATION_GATE_MM
        ),
        "sampled_penetration_le_0p8mm": bool(
            sampled_pen <= PENETRATION_GATE_MM
        ),
        "self_collision_le_1N": bool(max_self <= CONTACT_FORCE_GATE_N),
        "hand_environment_le_1N": bool(max_env <= CONTACT_FORCE_GATE_N),
        "support_removed_during_carry": carry_off_table,
        "bilateral_force_during_carry": bilateral_carry,
        "stationary_hold_ge_10s": bool(
            stationary_hold_s >= STATIONARY_HOLD_GATE_S
        ),
        "carry_50mm": carry_50mm,
        "placement_complete": placement_complete,
        "release_retraction_complete": release_retraction_complete,
        "all_phases_present": all_phases,
        "completed": completed,
    }
    failed_checks = [name for name, ok in checks.items() if not ok]

    metrics = {
        "logged_seconds": _num(time[-1]),
        "frames": int(frame_count),
        "control_dt_s": _num(control_dt),
        "finite_state": finite_state,
        "substep_count": int(len(arrays["substep_time_s"])),
        "substep_max_penetration_mm": _num(substep_pen),
        "sampled_max_penetration_mm": _num(sampled_pen),
        "max_self_force_N": _num(max_self),
        "max_hand_environment_N": _num(max_env),
        "carry_frames": int(carry.sum()),
        "carry_duration_s": _num(carry_duration),
        "min_carry_bottom_gap_mm": _opt_num(carry_gap_min),
        "max_carry_support_N": _opt_num(carry_support_max),
        "min_carry_thumb_N": _opt_num(carry_thumb_min),
        "min_carry_index_N": _opt_num(carry_index_min),
        "min_carry_simultaneous_N": _opt_num(carry_simultaneous_min),
        "carry_maintain_fraction": _opt_num(carry_maintain_fraction),
        "support_removed_frames": support_removed_frames,
        "support_removed_hold_s": _num(support_removed_hold_s),
        "stationary_hold_s": _num(stationary_hold_s),
        "stationary_still_hold_s": _num(stationary_still_hold_s),
        "reported_max_stationary_hold_s": _opt_num(
            result.get("max_stationary_hold_s")
        ),
        "reported_max_unsupported_hold_s": _opt_num(
            result.get("max_unsupported_hold_s")
        ),
        "final_dx_mm": _num(final_dx),
        "final_dy_mm": _num(final_dy),
        "final_horizontal_displacement_mm": _num(final_horizontal),
        "max_horizontal_displacement_mm": _num(max_horizontal),
        "goal_error_mm": _num(goal_error),
        "final_support_N": _num(final_support),
        "final_bottom_gap_mm": _num(final_gap),
        "final_withdrawal_mm": _num(final_withdrawal),
        "final_item_speed_m_s": _num(final_speed),
        "final_inside_goal_csv": final_inside_goal_csv,
        "computed_footprint_inside": footprint_inside,
        "tail_start_s": _num(time[tail][0]),
        "tail_force_max_N": _num(tail_force_max),
        "tail_support_min_N": _num(tail_support_min),
        "tail_withdrawal_min_mm": _num(tail_withdrawal_min),
        "tail_speed_max_m_s": _num(tail_speed_max),
        "released_tail": released_tail,
        "supported_tail": supported_tail,
        "withdrawn_tail": withdrawn_tail,
        "settled_tail": settled_tail,
        "max_abs_clearance_delta_mm": _num(clearance_delta),
        "initial_object_pose_xyzw": [float(value) for value in initial],
        "goal_xy_m": [float(value) for value in goal],
        "object_xml": result.get("object_xml"),
    }

    return {
        "tag": tag,
        "side": side,
        "passed": bool(all(checks.values())),
        "failed_checks": failed_checks,
        "stop": result.get("stop"),
        "run_reported_passed": bool(result.get("passed", False)),
        "missing_phases": missing_phases,
        "logged_phases": sorted(set(str(value) for value in phase)),
        "phase_counts": phase_counts,
        "stage_first_time_s": stage_first_time_s,
        "checks": checks,
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Independently audit recorded Mineral v3 collisionfix transfer "
            "runs from CSV/NPZ; no simulation is run."
        )
    )
    parser.add_argument(
        "--side",
        choices=("left", "right", "all"),
        default="all",
        help="side to audit when --tag is not given (default: all)",
    )
    parser.add_argument(
        "--run-label",
        default="collisionfix",
        help="run label passed to run_mineral_v3_grasp.py (default: collisionfix)",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="audit one exact tag instead of <side>_transfer_<run-label>",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help=f"recorded-run directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="print the audit JSON only; do not write <tag>_audit.json",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if args.tag:
        side = (
            "left"
            if args.tag.startswith("left_")
            else "right"
            if args.tag.startswith("right_")
            else "unknown"
        )
        audits = {side: audit_tag(args.tag, side, out_dir)}
        run_label = None
    else:
        sides = ("left", "right") if args.side == "all" else (args.side,)
        audits = {
            side: audit_tag(f"{side}_transfer_{args.run_label}", side, out_dir)
            for side in sides
        }
        run_label = args.run_label

    payload = {
        "run_label": run_label,
        "out_dir": str(out_dir),
        "passed": bool(all(audit["passed"] for audit in audits.values())),
        "sides": audits,
    }
    print(json.dumps(payload, indent=2))

    if not args.no_write:
        for audit in audits.values():
            if "tag" in audit:
                path = out_dir / f"{audit['tag']}_audit.json"
                path.write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

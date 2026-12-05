"""Functional grasp validation of the Mineral v3 prototype hand on the 50 g pebble.

Same controller, safety gates and evidence fields as the accepted rigid-pebble
transfer trial.  Differences are limited to the independent prototype model:

* actions are 31 instead of 27 (four MCP lateral axes), mapped by name;
* PIP->DIP coordination: the DIP action is derived from PIP with the planned
  residual and is excluded from the controller IK free variables, so planner FK
  and runtime targets agree;
* every physics substep is audited for item penetration and self/environment
  contact force with a hard stop.
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from mineral_grasp_scene import (
    CONTROL_DT,
    DT,
    OUT,
    ROOT,
    SubstepRecorder,
    apply_transfer_physics,
    baseline_q0,
    build_hand,
    instrument_cpu,
    model_metadata,
)
from antipodal_plan import PinchPlanner
from common import A, initialize, native_fk
from hold_safety import DepthGuard, StoneClearance

DIP_ACTIONS = ("digit_2_flex_3",)


def project_law(canonical, hand, residual):
    """Apply ``DIP = ratio * PIP + residual`` in canonical space."""
    out = canonical.copy()
    for digit in (2, 3, 4, 5):
        pip_name, dip_name = f"digit_{digit}_flex_2", f"digit_{digit}_flex_3"
        pip = hand.action_names.index(pip_name)
        dip = hand.action_names.index(dip_name)
        out[dip] = np.clip(
            hand.pip_dip_ratio * out[pip] + residual.get(digit, 0.0),
            hand.action_lower[dip],
            hand.action_upper[dip],
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--run-label", default="")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--plan-suffix", default="")
    parser.add_argument("--grip-gate", type=float, default=None)
    args = parser.parse_args()

    gate_force = args.grip_gate if args.grip_gate is not None else (0.60 if args.side == "left" else 0.525)
    tag = args.side + "_transfer_" + (args.run_label or "mineral_v3")
    plan_path = OUT / f"plan_{args.side}{args.plan_suffix}.json"
    if not plan_path.exists():
        plan_path = ROOT / "configs/hand_vnext/pebble" / plan_path.name
    plan = json.loads(plan_path.read_text())
    if not plan["feasible"]:
        raise RuntimeError("No geometrically feasible opposing-pad plan")

    hand, xml = build_hand(args.side)
    apply_transfer_physics(hand)
    q0 = baseline_q0(hand, args.side)
    canonical = np.array(plan["q"], dtype=float)
    if canonical.shape != (len(hand.action_names),):
        raise RuntimeError("plan action vector does not match prototype actions")
    residual = {int(k): float(v) for k, v in plan["distal_residual_rad"].items()}
    canonical = project_law(canonical, hand, residual)
    base = canonical.copy()
    q0[hand.action_indices] = canonical * hand.signs

    planner = PinchPlanner(hand, q0)
    planner.pad = np.array(plan["pad_local"])
    planner.normal = np.array(plan["pad_normal_local"])
    patch = np.array(plan["patch_local"])
    normal = np.array(plan["normal_local"])

    initialize(hand, q0)
    instrument_cpu(hand)
    hand.set_distal_residual(residual)

    recorder = SubstepRecorder(hand)
    shape_body = hand.model.shape_body.numpy()
    stone0 = hand.state.body_q.numpy()[hand.item].copy()
    mass = float(hand.model.body_mass.numpy()[hand.item])
    clearance = StoneClearance(xml)
    depth_guard = DepthGuard(0.72, 0.68)

    free = np.array(
        [
            i
            for i in planner.finger
            if hand.action_names[i] not in DIP_ACTIONS
        ]
    )
    grip_target = 0.75
    maintain = 0.525
    lift_mm = 10.0
    lift_seconds = 4.0
    carry_seconds = 2.0
    max_indent_mm = 4.0
    closure_rate_mm_s = 0.5
    post_gate_seconds = 30.0
    freeze_clearance_mm = 3.0

    indent = np.full(2, -0.0008)
    filtered = np.zeros(2)
    last = np.zeros(2)
    ready = 0.0
    lift_start = None
    lift_elapsed = 0.0
    lift = 0.0
    lift_ref = None
    hold_patch_world = None
    hold_normals_world = None
    freeze_time = None
    freeze_pose = None
    freeze_wrist = None
    freeze_height = None
    hold_force_floor = None
    slip_bonus = np.zeros(2)
    stationary_held = 0.0
    stationary_best = 0.0
    last_height = None
    down_speed = 0.0
    last_depth = 0.0
    clear_ready = 0.0
    freeze_clearance = None

    up = R.from_quat(hand.orientation).inv().apply([0.0, 0.0, 1.0])
    if args.side == "right":
        up = A @ up
    motion_phase = None
    motion_elapsed = 0.0
    motion_shift = np.zeros(3)
    carry_vector = None
    release_shift = None
    last_support = 0.0
    support_ready = 0.0
    release_ready = 0.0
    settled = 0.0
    carry_bad = 0.0
    carry_clean = True
    events_phase = []
    passed_transfer = False
    release_pad_z = None
    withdrawal = 0.0
    last_item_pos = stone0[:3].copy()
    goal_xy = stone0[:2] + [0.05, 0.0]

    def world_to_wrist(v):
        out = R.from_quat(hand.orientation).inv().apply(v)
        return A @ out if args.side == "right" else out

    def smooth(u):
        u = np.clip(u, 0, 1)
        return u * u * (3 - 2 * u)

    rows = []
    bframes = []
    qframes = []
    targets = []
    contacts = []
    rec = {"shape0": [], "shape1": []}
    bq = hand.state.body_q.numpy().copy()
    q = hand.state.joint_q.numpy().copy()
    goal_error = float("nan")
    inside_goal = False
    withdrawal = 0.0
    item_speed = 0.0
    held = 0.0
    best = 0.0
    stop = "time_limit"
    wall = time.perf_counter()
    planned_min_gap_mm = 0.0
    frame_limit = args.max_frames or int((post_gate_seconds + 10) * 100)
    guard_trip = None

    for frame in range(frame_limit):
        t = frame * CONTROL_DT
        previous_command = canonical.copy()
        previous_shift = motion_shift.copy()
        previous_elapsed = motion_elapsed
        guard_active = depth_guard.update(last_depth)

        if frame >= 25 and frame % 5 == 0:
            target_force = (
                np.full(2, grip_target) if freeze_time is None else hold_force_floor
            )
            delta = (closure_rate_mm_s / 1000) * 0.05 * np.clip(
                (target_force - filtered) / target_force, -1, 1
            )
            if freeze_time is not None and motion_phase in (None, "carry"):
                if (
                    freeze_height - hand.state.body_q.numpy()[hand.item, 2] > 0.00005
                    and down_speed > 0.00005
                    and not guard_active
                ):
                    extra = np.minimum(0.00001, 0.0004 - slip_bonus)
                    delta += extra
                    slip_bonus += extra
            if motion_phase in ("release", "retract", "settle"):
                delta = (
                    np.full(2, -0.0005 * 0.05)
                    if motion_phase == "release"
                    else np.zeros(2)
                )
            delta = (
                depth_guard.limit_closure(delta)
                if motion_phase not in ("retract", "settle")
                else delta
            )
            for k in range(2):
                if filtered[k] > filtered[1 - k] + 0.10:
                    delta[k] = min(delta[k], 0.0)
            indent = np.clip(
                indent + delta,
                -0.006 if motion_phase in ("release", "retract", "settle") else -0.001,
                max_indent_mm / 1000,
            )

        if min(last) >= gate_force and min(filtered) >= gate_force:
            ready += CONTROL_DT
        else:
            ready = 0.0
        if lift_start is None and ready >= 0.2:
            lift_start = t
            lift_ref = hand.state.body_q.numpy()[hand.item].copy()
        if (
            lift_start is not None
            and freeze_time is None
            and min(filtered) >= maintain
            and not guard_active
        ):
            lift_elapsed += CONTROL_DT
            u = min(1.0, lift_elapsed / lift_seconds)
            lift = lift_mm / 1000 * u * u * (3 - 2 * u)

        phase = (
            "settle"
            if frame < 25
            else "tighten"
            if lift_start is None
            else "retighten"
            if min(filtered) < maintain
            else "lift"
            if lift_elapsed < lift_seconds
            else "hold"
        )
        if guard_active:
            phase = "depth_relief"
        canonical[:6] = base[:6]
        canonical[:3] += up * lift
        if freeze_time is not None:
            canonical[:6] = freeze_wrist
            phase = "depth_relief" if guard_active else "stationary_hold"
        if motion_phase is not None:
            if motion_phase == "carry":
                if not guard_active and min(filtered) >= maintain:
                    motion_elapsed += CONTROL_DT
                motion_shift[:2] = carry_vector * smooth(
                    motion_elapsed / carry_seconds
                )
            elif motion_phase == "lower":
                if not guard_active and last_support < 0.25:
                    motion_shift[2] = max(-0.012, motion_shift[2] - 0.002 * CONTROL_DT)
            elif motion_phase == "retract":
                motion_elapsed += CONTROL_DT
                motion_shift = release_shift + np.array(
                    [0, 0, 0.025 * smooth(motion_elapsed / 1.5)]
                )
            canonical[:6] = freeze_wrist
            canonical[:3] += world_to_wrist(motion_shift)
            phase = motion_phase

        if frame % 5 == 0:
            planner.m, planner.d = native_fk(hand, hand.state.joint_q.numpy())
            pose = (
                hand.state.body_q.numpy()[hand.item].copy()
                if lift_ref is None
                else lift_ref.copy()
            )
            if lift_ref is not None:
                pose[:3] += np.array([0, 0, lift])
            r = R.from_quat(pose[3:]).as_matrix()
            world_patch = patch @ r.T + pose[:3]
            world_normal = normal @ r.T
            if freeze_time is not None:
                world_patch = hold_patch_world.copy() + motion_shift
                world_normal = hold_normals_world.copy()
            if plan.get("horizontal_press", False):
                world_normal[:, 2] = 0.0
                world_normal /= np.linalg.norm(world_normal, axis=1)[:, None]
            desired = world_patch - indent[:, None] * world_normal
            old = canonical.copy()
            lo = np.maximum(
                hand.action_lower[free], old[free] - 0.04
            )
            hi = np.minimum(hand.action_upper[free], old[free] + 0.04)

            def objective(x):
                trial = old.copy()
                trial[free] = x
                trial = project_law(trial, hand, residual)
                points, normals = planner.forward(trial)
                return np.r_[
                    6 * (points - desired).ravel(),
                    0.015 * (normals + world_normal).ravel(),
                    30 * np.minimum(planner.gaps() - 0.0003, 0),
                    0.0003 * (x - old[free]),
                ]

            res = least_squares(
                objective,
                np.clip(old[free], lo + 1e-8, hi - 1e-8),
                bounds=(lo, hi),
                diff_step=1e-4,
                max_nfev=35,
                gtol=1e-8,
                ftol=1e-8,
                xtol=1e-8,
            )
            trial = old.copy()
            trial[free] = res.x
            trial = project_law(trial, hand, residual)
            planner.forward(trial)
            path_safe = True
            for alpha in [0.25, 0.5, 0.75, 1.0]:
                planner.forward(
                    project_law(old + alpha * (trial - old), hand, residual)
                )
                if min(planner.gaps()) <= 0.0001:
                    path_safe = False
                    break
            if path_safe:
                canonical = trial
            planner.forward(project_law(canonical, hand, residual))
            planned_min_gap_mm = float(min(planner.gaps()) * 1000)

        canonical = np.clip(canonical, hand.action_lower, hand.action_upper)
        if motion_phase is not None:
            full_safe = True
            for alpha in [0.25, 0.5, 0.75, 1.0]:
                planner.forward(
                    project_law(
                        previous_command + alpha * (canonical - previous_command),
                        hand,
                        residual,
                    )
                )
                if min(planner.gaps()) <= 0.0001:
                    full_safe = False
                    break
            if not full_safe:
                canonical = previous_command
                motion_shift = previous_shift
                motion_elapsed = previous_elapsed
            planner.forward(project_law(canonical, hand, residual))
            planned_min_gap_mm = float(min(planner.gaps()) * 1000)

        drive = canonical.copy()
        hand.set_targets(drive)
        hand.stone_impulse.zero_()
        hand.stone_normal_impulse.zero_()
        try:
            hand.advance(CONTROL_DT, substep_hook=recorder)
        except RuntimeError as error:
            guard_trip = str(error)
            stop = "substep_guard:" + guard_trip
            break

        bq = hand.state.body_q.numpy()
        q = hand.state.joint_q.numpy()
        if not np.isfinite(bq).all() or not np.isfinite(q).all():
            stop = "nonfinite"
            break
        f = hand.stone_impulse.numpy() / CONTROL_DT
        loads = hand.stone_normal_impulse.numpy() / CONTROL_DT
        last = loads[:2].copy()
        filtered = 0.8 * filtered + 0.2 * last
        rise = float((bq[hand.item, 2] - stone0[2]) * 1000)
        lateral = float(np.linalg.norm(bq[hand.item, :2] - stone0[:2]) * 1000)
        bottom_clearance = clearance.mm(bq[hand.item])
        qualified = (
            rise >= 2
            and bottom_clearance > 0
            and loads[3] < 0.02
            and min(loads[:2]) > 0.02
        )
        clear_ready = (
            clear_ready + CONTROL_DT
            if qualified and bottom_clearance >= freeze_clearance_mm
            else 0.0
        )
        held = held + CONTROL_DT if qualified else 0.0
        best = max(best, held)
        if last_height is not None:
            down_speed = 0.8 * down_speed + 0.2 * (
                last_height - bq[hand.item, 2]
            ) / CONTROL_DT
        last_height = float(bq[hand.item, 2])

        if (
            freeze_time is None
            and clear_ready >= 0.10
            and not guard_active
        ):
            freeze_clearance = bottom_clearance
            freeze_time = hand.time
            freeze_pose = bq[hand.item].copy()
            freeze_wrist = canonical[:6].copy()
            freeze_height = float(bq[hand.item, 2])
            hold_force_floor = np.clip(
                np.maximum(filtered, grip_target), grip_target, 0.85
            )
            hold_points, _ = planner.forward(project_law(canonical, hand, residual))
            hold_patch_world = hold_points + indent[:, None] * world_normal
            hold_normals_world = world_normal.copy()
        if freeze_time is not None and motion_phase is None and stationary_held >= 10.0:
            motion_phase = "carry"
            motion_elapsed = 0.0
            carry_vector = goal_xy - bq[hand.item, :2]
            events_phase.append({"time_s": hand.time, "phase": "carry"})
        if freeze_time is not None and hand.time > freeze_time and motion_phase is None:
            stationary_held = stationary_held + CONTROL_DT if qualified else 0.0
            stationary_best = max(stationary_best, stationary_held)

        rec = hand.contact_records()
        distances = np.asarray(hand.rigid.mj_data.contact.dist)
        depth = 0.0
        self_force = 0.0
        hand_environment_force = 0.0
        self_pair = ""
        events = []
        pad_angles = [[], []]
        pad_z = [[], []]
        surface_n = [[], []]
        for j, (s0, s1) in enumerate(zip(rec["shape0"], rec["shape1"])):
            x, y = shape_body[s0], shape_body[s1]
            mag = float(np.linalg.norm(rec["force_on_shape0_world_N"][j]))
            if 0 <= x < hand.hand_body_count and 0 <= y < hand.hand_body_count and mag > self_force:
                self_force = mag
                self_pair = hand.body_names[x] + "|" + hand.body_names[y]
            if hand.item not in [x, y] and (
                (0 <= x < hand.hand_body_count) != (0 <= y < hand.hand_body_count)
            ):
                hand_environment_force = max(hand_environment_force, mag)
            if hand.item not in [x, y] or mag < 0.001:
                continue
            depth = max(depth, max(0.0, -float(distances[j])) * 1000)
            force = rec["force_on_shape0_world_N"][j] * (1 if x == hand.item else -1)
            body = y if x == hand.item else x
            group = (
                0
                if body == hand.thumb
                else 1
                if body == hand.index
                else 2
                if 0 <= body < hand.hand_body_count
                else 3
            )
            point = rec["point_on_shape0_world_m"][j]
            outward = rec["normal_world"][j] * (-1 if x == hand.item else 1)
            events.append(np.r_[point, force, group, outward].tolist())
            if group < 2:
                surface_n[group].append(
                    R.from_quat(bq[body, 3:]).inv().apply(outward)
                )
                local = R.from_quat(bq[body, 3:]).inv().apply(point - bq[body, :3])
                pad_angles[group].append(
                    float(np.rad2deg(np.arctan2(local[0], local[1])))
                )
                pad_z[group].append(float(local[2] / planner.length[group]))

        lateral_force = float(np.linalg.norm(f[:2, :2].sum(0)))
        horizontal_cos = float(
            np.dot(f[0, :2], f[1, :2])
            / max(1e-12, np.linalg.norm(f[0, :2]) * np.linalg.norm(f[1, :2]))
        )
        com_world = bq[hand.item, :3] + R.from_quat(bq[hand.item, 3:]).apply(
            hand.model.body_com.numpy()[hand.item]
        )
        torque = np.zeros(3)
        for event in events:
            if event[6] < 3:
                torque += np.cross(
                    np.array(event[:3]) - com_world, np.array(event[3:6])
                )
        last_depth = depth
        last_support = float(loads[3])
        goal_error = float(np.linalg.norm(bq[hand.item, :2] - goal_xy) * 1000)
        item_speed = float(
            np.linalg.norm(bq[hand.item, :3] - last_item_pos) / CONTROL_DT
        )
        last_item_pos = bq[hand.item, :3].copy()
        pad_z_actual = np.array(
            [
                (R.from_quat(bq[j, 3:]).apply(planner.pad[k]) + bq[j, :3])[2]
                for k, j in enumerate(planner.nb)
            ]
        )
        if release_pad_z is not None:
            withdrawal = float((pad_z_actual.mean() - release_pad_z) * 1000)
        world_vertices = (
            R.from_quat(bq[hand.item, 3:]).apply(clearance.vertices)
            + bq[hand.item, :3]
        )
        inside_goal = bool(np.all(np.abs(world_vertices[:, :2] - goal_xy) <= 0.015))

        if motion_phase == "carry":
            bad = (
                bottom_clearance <= 0
                or loads[3] >= 0.02
                or min(loads[:2]) <= 0.02
            )
            carry_bad = carry_bad + CONTROL_DT if bad else 0.0
            if bad:
                carry_clean = False
            if motion_elapsed >= carry_seconds and goal_error < 5 and not bad:
                motion_phase = "lower"
                motion_elapsed = 0.0
                events_phase.append({"time_s": hand.time, "phase": "lower"})
        elif motion_phase == "lower":
            support_ready = (
                support_ready + CONTROL_DT
                if loads[3] >= 0.25 and bottom_clearance < 0.3 and goal_error < 5
                else 0.0
            )
            if support_ready >= 0.1:
                motion_phase = "release"
                events_phase.append({"time_s": hand.time, "phase": "release"})
        elif motion_phase == "release":
            release_ready = (
                release_ready + CONTROL_DT
                if sum(loads[:3]) < 0.02 and loads[3] > 0.25
                else 0.0
            )
            if release_ready >= 0.2:
                release_shift = motion_shift.copy()
                release_pad_z = float(pad_z_actual.mean())
                motion_phase = "retract"
                motion_elapsed = 0.0
                events_phase.append({"time_s": hand.time, "phase": "retract"})
        elif motion_phase == "retract" and motion_elapsed >= 1.5:
            motion_phase = "settle"
            events_phase.append({"time_s": hand.time, "phase": "settle"})
        elif motion_phase == "settle":
            settled = (
                settled + CONTROL_DT
                if inside_goal
                and goal_error < 5
                and sum(loads[:3]) < 0.02
                and loads[3] > 0.25
                and withdrawal > 20
                and item_speed < 0.003
                else 0.0
            )
            if settled >= 1.0:
                passed_transfer = True

        row = dict(
            hand_environment_peak_N=hand_environment_force,
            goal_error_mm=goal_error,
            inside_goal=inside_goal,
            withdrawal_mm=withdrawal,
            item_speed_m_s=item_speed,
            carry_elapsed_s=motion_elapsed,
            settled_s=settled,
            transfer_shift_x_mm=float(motion_shift[0] * 1000),
            transfer_shift_z_mm=float(motion_shift[2] * 1000),
            planned_min_gap_mm=planned_min_gap_mm,
            bottom_clearance_mm=bottom_clearance,
            clearance_ready_s=clear_ready,
            depth_guard_active=guard_active,
            stationary_held_s=stationary_held,
            downward_speed_mm_s=float(down_speed * 1000),
            slip_extra_mm=float(max(slip_bonus) * 1000),
            wrist_frozen=freeze_time is not None,
            hand_torque_about_com_Nm=float(np.linalg.norm(torque)),
            hand_torque_com_x_Nm=float(torque[0]),
            hand_torque_com_y_Nm=float(torque[1]),
            hand_torque_com_z_Nm=float(torque[2]),
            wrist_position_tracking_error_mm=float(
                np.linalg.norm(q[hand.action_indices[:3]] * hand.signs[:3] - canonical[:3])
                * 1000
            ),
            thumb_surface_normal_y=float(np.mean(surface_n[0], axis=0)[1])
            if surface_n[0]
            else 0.0,
            thumb_surface_normal_z=float(np.mean(surface_n[0], axis=0)[2])
            if surface_n[0]
            else 0.0,
            index_surface_normal_y=float(np.mean(surface_n[1], axis=0)[1])
            if surface_n[1]
            else 0.0,
            index_surface_normal_z=float(np.mean(surface_n[1], axis=0)[2])
            if surface_n[1]
            else 0.0,
            time_s=hand.time,
            phase=phase,
            thumb_N=float(loads[0]),
            index_N=float(loads[1]),
            other_hand_N=float(loads[2]),
            hand_up_N=float(f[:3, 2].sum()),
            support_up_N=float(f[3, 2]),
            external_support_normal_N=float(loads[3]),
            weight_N=mass * 9.81,
            lift_mm=rise,
            lateral_mm=lateral,
            commanded_lift_mm=lift * 1000,
            grip_ready_s=ready,
            held_s=held,
            net_horizontal_force_N=lateral_force,
            horizontal_force_cos=horizontal_cos,
            self_contact_peak_N=self_force,
            self_contact_pair=self_pair,
            max_target_overlap_mm=depth,
            thumb_indent_mm=float(indent[0] * 1000),
            index_indent_mm=float(indent[1] * 1000),
            thumb_pad_angle_deg=float(np.mean(pad_angles[0]))
            if pad_angles[0]
            else 0.0,
            index_pad_angle_deg=float(np.mean(pad_angles[1]))
            if pad_angles[1]
            else 0.0,
            thumb_contact_axial_fraction=float(np.mean(pad_z[0]))
            if pad_z[0]
            else 0.0,
            index_contact_axial_fraction=float(np.mean(pad_z[1]))
            if pad_z[1]
            else 0.0,
            dip_1_target=float(drive[hand.action_names.index("digit_1_flex_2")]),
            dip_2_target=float(drive[hand.action_names.index("digit_2_flex_3")]),
        )
        rows.append(row)
        bframes.append(bq.copy())
        qframes.append(q.copy())
        targets.append(drive.copy())
        contacts.append(events)
        if frame % 50 == 0:
            print(tag, json.dumps(row), flush=True)
        if hand_environment_force > 1.0:
            stop = "hand_environment_contact"
            break
        if self_force > 1.0 or depth > 0.8:
            stop = "contact_limit"
            break
        if lateral > 80 or abs(bq[hand.item, 1] - stone0[1]) > 0.02:
            stop = "outside_transfer_workspace"
            break
        if carry_bad > 0.05:
            stop = "carry_contact_lost"
            break
        if passed_transfer:
            stop = "transfer_complete"
            break
        if lift_start is not None and t - lift_start >= post_gate_seconds:
            stop = "lift_trial_ended"
            break
    if lift_start is None and stop == "time_limit":
        stop = "grip_not_ready"

    if not rows:
        substep = recorder.arrays()
        report = dict(
            task="mineral_v3_pick_transfer_place_release",
            side=args.side,
            passed=False,
            stop=stop,
            substep_guard_trip=guard_trip,
            seconds=hand.time,
            wall_s=time.perf_counter() - wall,
            initial_object_pose_xyzw=stone0.tolist(),
            object_xml=str(xml.relative_to(OUT.parents[2])),
            mass_kg=mass,
            distal_residual_rad={str(k): v for k, v in residual.items()},
            substep_count=int(len(substep["substep_time_s"])),
            substep_max_penetration_mm=float(
                np.max(substep["substep_max_penetration_mm"])
            )
            if len(substep["substep_max_penetration_mm"])
            else 0.0,
            substep_max_self_contact_N=float(
                np.max(substep["substep_self_force_N"])
            )
            if len(substep["substep_self_force_N"])
            else 0.0,
            substep_max_hand_environment_N=float(
                np.max(substep["substep_hand_environment_N"])
            )
            if len(substep["substep_hand_environment_N"])
            else 0.0,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / (tag + "_result.json")).write_text(json.dumps(report, indent=2))
        print("RESULT", json.dumps(report), flush=True)
        return

    substep = recorder.arrays()
    substep_max = (
        float(np.max(substep["substep_max_penetration_mm"]))
        if len(substep["substep_time_s"])
        else 0.0
    )
    live_friction = np.asarray(hand.rigid.mj_data.contact.friction)
    active_mu = []
    for j, (s0, s1) in enumerate(zip(rec["shape0"], rec["shape1"])):
        if hand.item in [shape_body[s0], shape_body[s1]] and any(
            0 <= b < hand.hand_body_count for b in [shape_body[s0], shape_body[s1]]
        ):
            active_mu.append(float(live_friction.reshape(-1, 5)[j, 0]))

    report = dict(
        task="mineral_v3_pick_transfer_place_release",
        side=args.side,
        goal_xy_m=goal_xy.tolist(),
        requested_transfer_mm=50.0,
        actual_final_dx_mm=float((bq[hand.item, 0] - stone0[0]) * 1000),
        goal_error_mm=goal_error,
        final_withdrawal_mm=withdrawal,
        final_inside_goal=inside_goal,
        carry_clean=carry_clean,
        phase_events=events_phase,
        guard_trigger_mm=0.72,
        guard_release_mm=0.68,
        closure_rate_mm_s=closure_rate_mm_s,
        planner_collision_version="all_skin_pairs_v1",
        planner_self_pair_count=len(planner.self_clear_pairs),
        initial_object_pose_xyzw=stone0.tolist(),
        safety_version="clearance_depth_v1",
        freeze_clearance_threshold_mm=freeze_clearance_mm,
        freeze_actual_clearance_mm=freeze_clearance,
        max_bottom_clearance_mm=max(r["bottom_clearance_mm"] for r in rows),
        depth_guard_samples=sum(r["depth_guard_active"] for r in rows),
        wrist_freeze_time_s=freeze_time,
        max_stationary_hold_s=stationary_best,
        hold_force_floor_N=None if hold_force_floor is None else hold_force_floor.tolist(),
        max_target_indent_mm=max_indent_mm,
        post_gate_seconds=post_gate_seconds,
        maintain_force_N=maintain,
        live_hand_stone_friction=sorted(set(active_mu)),
        gravity_compensation=False,
        requested_lift_mm=lift_mm,
        lift_duration_s=lift_seconds,
        mode="antipodal_prototype",
        passed=bool(passed_transfer and carry_clean and stop == "transfer_complete"),
        stop=stop,
        substep_guard_trip=guard_trip,
        seconds=hand.time,
        wall_s=time.perf_counter() - wall,
        object_xml=str(xml.relative_to(OUT.parents[2])),
        mass_kg=mass,
        friction=0.9,
        solver_profile="elliptic100_cpu",
        distal_residual_rad={str(k): v for k, v in residual.items()},
        lift_gate_started_s=lift_start,
        max_unsupported_hold_s=best,
        max_lift_mm=max(r["lift_mm"] for r in rows),
        max_lateral_mm=max(r["lateral_mm"] for r in rows),
        max_thumb_N=max(r["thumb_N"] for r in rows),
        max_index_N=max(r["index_N"] for r in rows),
        max_self_contact_N=max(r["self_contact_peak_N"] for r in rows),
        max_target_overlap_mm=max(r["max_target_overlap_mm"] for r in rows),
        substep_count=int(len(substep["substep_time_s"])),
        substep_max_penetration_mm=substep_max,
        substep_max_self_contact_N=float(
            np.max(substep["substep_self_force_N"])
        )
        if len(substep["substep_self_force_N"])
        else 0.0,
        substep_max_hand_environment_N=float(
            np.max(substep["substep_hand_environment_N"])
        )
        if len(substep["substep_hand_environment_N"])
        else 0.0,
        grip_target_each_finger_N=grip_target,
        grip_gate_each_finger_N=gate_force,
        grip_gate_duration_s=0.2,
        force_limits_Nm={"thumb": 0.2, "index": 0.1},
        plan=plan["chosen"],
        contact_policy="stone COM surface patches; lifted reference until wrist freezes; continuous frozen finger targets at wrist stop; force and slip-based horizontal tightening only",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / (tag + ".npz"),
        time=np.array([r["time_s"] for r in rows]),
        body_q=np.asarray(bframes),
        joint_q=np.asarray(qframes),
        target=np.asarray(targets),
        body_names=np.asarray(hand.model.body_label),
        phase=np.array([r["phase"] for r in rows]),
        **substep,
    )
    with (OUT / (tag + ".csv")).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / (tag + "_contacts.json")).write_text(json.dumps(contacts))
    (OUT / (tag + "_result.json")).write_text(json.dumps(report, indent=2))
    metadata = model_metadata(hand, args.side, xml, q0)
    metadata["plan_residual_rad"] = {str(k): v for k, v in residual.items()}
    metadata["plan_file"] = str(plan_path.relative_to(ROOT))
    metadata["controller"] = dict(
        control_dt_s=CONTROL_DT,
        dt_s=DT,
        free_ik_actions=[hand.action_names[i] for i in free],
        dip_actions=list(DIP_ACTIONS),
        pip_dip_ratio=hand.pip_dip_ratio,
        grip_target_N=grip_target,
        maintain_N=maintain,
        gate_N=gate_force,
        max_indent_mm=max_indent_mm,
        closure_rate_mm_s=closure_rate_mm_s,
        lift_mm=lift_mm,
        lift_seconds=lift_seconds,
        carry_seconds=carry_seconds,
        post_gate_seconds=post_gate_seconds,
    )
    (OUT / f"metadata_{args.side}.json").write_text(json.dumps(metadata, indent=2))
    (OUT / (tag + "_metadata.json")).write_text(json.dumps(metadata, indent=2))
    print("RESULT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

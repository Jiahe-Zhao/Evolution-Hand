"""Shared helpers for the opt-in AX50 hand prototype validators."""
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ax50_hand_vnext import PrototypeHand  # noqa: E402
from ax50_visualskin import asset_path  # noqa: E402

DIGITS = (2, 3, 4, 5)
SEGMENTS = (1, 2, 3)


def build(side="left", **kwargs):
    kwargs.setdefault("device", "cpu")
    return PrototypeHand(side=side, **kwargs)


def action_index(hand, name):
    return hand.action_names.index(name)


def rest_body_poses(hand):
    """Copy rest poses; the live Warp buffer is reused by state swaps."""
    return hand.state.body_q.numpy().copy()


def body_position(hand, name):
    return hand.state.body_q.numpy()[hand.body_names_all.index(name), :3].copy()


def tip_surface(side, bone="link_2_3", scale=1.0):
    """World rest point of the farthest +Z skin vertex owned by ``bone``."""
    from ax50_hand_vnext.prototype import scale_display_skin

    z = dict(np.load(asset_path(side) / "display_skin.npz"))
    vertices = scale_display_skin(z, scale)
    owner = z["bone_indices"][np.arange(len(z["vertices"])), np.argmax(z["weights"], axis=1)]
    b = list(z["bone_names"]).index(bone)
    rest = z["rest_body_q"][b]
    local = Rotation.from_quat(rest[3:]).inv().apply(vertices[owner == b] - rest[:3])
    tip_local = local[np.argmax(local[:, 2])]
    return Rotation.from_quat(rest[3:]).apply(tip_local) + rest[:3]


def obstacle_builder(center, radius=0.006, ke=20000.0, label="obstacle"):
    """Kinematic sphere used as an external contact obstacle."""
    center = np.asarray(center, dtype=float)

    def build_scene(b):
        body = b.add_body(
            xform=wp.transform(center, wp.quat_identity()),
            mass=0.0,
            is_kinematic=True,
            label=label,
        )
        b.add_shape_sphere(
            body,
            radius=float(radius),
            cfg=__import__("newton").ModelBuilder.ShapeConfig(
                density=0.0, mu=0.8, ke=float(ke), kd=100.0, gap=0.0008
            ),
            label=label + "_sphere",
        )

    return build_scene


def state_dict(hand):
    obs = hand.observe()
    return dict(
        time_s=float(obs["time_s"]),
        q=obs["joint_position"].tolist(),
        target=obs["target_joint_position"].tolist(),
        joint_forces=hand.joint_forces(),
        contacts=hand.contact_diagnostics(),
    )


def run_and_record(hand, targets=None, duration=0.3, dt=0.00025, chunk=0.02, residual=None):
    """Advance and retain collision maxima from every physics substep."""
    if targets is not None:
        hand.set_targets(targets, distal_residual=residual)
    samples = []
    n = max(1, round(duration / chunk))
    peak = {}

    def substep_peak():
        contact = hand.contact_diagnostics()
        for key in ("max_penetration_m", "max_contact_force_N", "self_contact_force_N", "external_contact_force_N"):
            peak[key] = max(peak.get(key, 0.0), contact[key])
        peak["max_contact_count"] = max(peak.get("max_contact_count", 0), contact["contact_count"])
        peak["max_self_contact_count"] = max(peak.get("max_self_contact_count", 0), contact["self_contact_count"])
        peak["max_external_contact_count"] = max(peak.get("max_external_contact_count", 0), contact["external_contact_count"])
        records = hand.contact_records()
        shape_body = hand.model.shape_body.numpy()
        bodies = hand.body_names_all
        pair_peaks = peak.setdefault("self_contact_pair_maxima", {})
        distances = hand.contact_separation()
        for i, (s0, s1) in enumerate(zip(records["shape0"], records["shape1"])):
            if not (0 <= shape_body[s0] < hand.hand_body_count and 0 <= shape_body[s1] < hand.hand_body_count):
                continue
            pair = tuple(sorted((bodies[shape_body[s0]], bodies[shape_body[s1]])))
            depth = max(0.0, -float(distances[i]))
            force = float(np.linalg.norm(records["force_on_shape0_world_N"][i]))
            key = "-".join(pair)
            old = pair_peaks.get(key, dict(pair=list(pair), max_penetration_m=0.0, max_force_N=0.0))
            if depth >= old["max_penetration_m"]:
                old["max_penetration_m"] = depth
                old["penetration_time_s"] = float(hand.time)
            if force >= old["max_force_N"]:
                old["max_force_N"] = force
                old["force_time_s"] = float(hand.time)
            pair_peaks[key] = old

    for _ in range(n):
        peak = {}
        # Python reduction requires synchronization, so do not capture this
        # measurement path in a CUDA graph. It still exercises normal stepping.
        for _ in range(round(chunk / dt)):
            hand.step(dt)
            substep_peak()
        row = state_dict(hand)
        row["substep_contact_maxima"] = dict(peak)
        samples.append(row)
    return samples


def collision_peaks(samples):
    """Reduce all recorded per-substep self-contact maxima without resampling."""
    pairs = {}
    for sample in samples:
        for key, row in sample["substep_contact_maxima"].get("self_contact_pair_maxima", {}).items():
            previous = pairs.get(key)
            if previous is None or row["max_penetration_m"] >= previous["max_penetration_m"]:
                pairs[key] = row
    result = {
        key: max((s["substep_contact_maxima"].get(key, 0.0) for s in samples), default=0.0)
        for key in (
            "max_penetration_m", "max_contact_force_N", "self_contact_force_N",
            "external_contact_force_N", "max_contact_count", "max_self_contact_count",
            "max_external_contact_count",
        )
    }
    result["self_contact_pair_maxima"] = sorted(pairs.values(), key=lambda row: row["max_penetration_m"], reverse=True)
    return result


def sweep(hand, name, values, duration_each=0.18, dt=0.00025, residual=None):
    """Command one action through ``values`` and record steady state at each."""
    samples = []
    for value in values:
        targets = hand.target_positions().copy()
        targets[action_index(hand, name)] = float(value)
        rows = run_and_record(
            hand, targets=targets, duration=duration_each, dt=dt, residual=residual
        )
        samples.append(dict(command=float(value), rows=rows))
    return samples


FAN_SIGNS = {2: 1.0, 3: 1.0, 4: -1.0, 5: -1.0}
FLEX_TARGETS = (0.30, 0.50, 0.35)


def coordinated_targets(hand, fraction):
    targets = hand.target_positions().copy()
    for digit in DIGITS:
        targets[action_index(hand, f"digit_{digit}_abduct")] = 0.15 * FAN_SIGNS[digit] * fraction
        for segment, target in enumerate(FLEX_TARGETS, 1):
            targets[action_index(hand, f"digit_{digit}_flex_{segment}")] = target * fraction
    return targets


def coordinated_fan_return(hand, dt=0.00025):
    """Explicit tested smooth coordinated path, not a generic motion range."""
    samples = []
    for outward in (True, False):
        for step in range(1, 51):
            u = step / 50
            fraction = u * u * (3 - 2 * u)
            if not outward:
                fraction = 1 - fraction
            targets = coordinated_targets(hand, fraction)
            samples.extend(run_and_record(hand, targets, duration=0.02, dt=dt, chunk=0.02))
    return samples


def coordinated_motion(hand, dt=0.00025):
    rest = hand.observe()["joint_position"].copy()
    samples = coordinated_fan_return(hand, dt=dt)
    final_q = hand.observe()["joint_position"].copy()
    targets = coordinated_targets(hand, 1.0)
    abduct_track = {}
    for digit in DIGITS:
        name = f"digit_{digit}_abduct"
        abduct_track[digit] = float(abs(samples[49]["q"][action_index(hand, name)]
                                        - targets[action_index(hand, name)]))
    flex_track = {
        name: float(abs(samples[49]["q"][action_index(hand, name)] - targets[action_index(hand, name)]))
        for digit in DIGITS
        for segment in (1, 2, 3)
        for name in (f"digit_{digit}_flex_{segment}",)
    }
    return dict(samples=samples, abduct_track=abduct_track, flex_track=flex_track,
                return_drift=float(np.max(np.abs(final_q - rest))))


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path

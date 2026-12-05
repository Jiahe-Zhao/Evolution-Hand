"""Plan the opposing-pad grasp on the Mineral v3 prototype hand.

The planner is the accepted rigid-pebble ``PinchPlanner``; only the hand model
differs.  The plan is re-solved on the prototype because the mineral_v3 surface,
anthro_v1 profile and four lateral DOFs change the pad geometry.  Action vectors
are mapped by name (the prototype has 31 actions, the baseline 27).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from mineral_grasp_scene import (
    ASSETS,
    OUT,
    apply_transfer_physics,
    baseline_q0,
    build_hand,
    model_metadata,
)
from antipodal_plan import PinchPlanner
from common import initialize, native_fk
from scipy.optimize import least_squares


def prototype_canonical(hand, baseline_action_q):
    """Map a 27-entry baseline action vector onto the 31 prototype actions."""
    base_names = [n for n in hand.joint_names if n and not n.endswith("_abduct")]
    base_actions = [n for n in base_names if n != "tissue"]
    if len(base_actions) != len(baseline_action_q):
        raise RuntimeError(
            f"baseline action count {len(base_actions)} != {len(baseline_action_q)}"
        )
    values = np.zeros(len(hand.action_names))
    for i, name in enumerate(base_actions):
        values[hand.action_names.index(name)] = baseline_action_q[i]
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--center-mode", default=None)
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()

    reference = json.loads((ASSETS / f"antipodal_com0_{args.side}.json").read_text())
    strategy = args.strategy or reference["strategy"]
    center_mode = args.center_mode or reference["center_mode"]
    horizontal_press = bool(reference["horizontal_press"])
    height_offset_mm = float(reference["height_offset_mm"])
    print(
        "reference",
        json.dumps(
            dict(
                strategy=strategy,
                center_mode=center_mode,
                horizontal_press=horizontal_press,
                height_offset_mm=height_offset_mm,
            )
        ),
        flush=True,
    )

    hand, xml = build_hand(args.side)
    apply_transfer_physics(hand)
    q0 = baseline_q0(hand, args.side)
    initialize(hand, q0)
    for _ in range(5):
        hand.step(0.00025)
    state = hand.state.joint_q.numpy()
    if not np.isfinite(state).all():
        raise RuntimeError("non-finite state after five prototype substeps")
    print("setup_ok q_size", state.shape, "time", hand.time, flush=True)

    planner = PinchPlanner(
        hand,
        q0,
        strategy=strategy,
        height_offset_mm=height_offset_mm,
        horizontal_press=horizontal_press,
        center_mode=center_mode,
    )
    print(
        "seed",
        json.dumps(
            dict(
                actions=hand.action_names,
                seed=planner.seed.tolist(),
                pad=planner.pad.tolist(),
                pad_length_m=planner.length,
                self_clear_pairs=len(planner.self_clear_pairs),
            )
        ),
        flush=True,
    )
    if args.setup_only:
        planner.forward(planner.seed)
        print("seed_gaps_mm", (planner.gaps() * 1000).tolist(), flush=True)
        print("seed_stone_gaps_mm", (planner.stone_gaps() * 1000).tolist(), flush=True)
        return

    start = time.perf_counter()
    plan = planner.plan()
    plan["wall_s"] = time.perf_counter() - start
    plan["reference_plan"] = {
        "strategy": reference["strategy"],
        "center_mode": reference["center_mode"],
        "horizontal_press": reference["horizontal_press"],
        "height_offset_mm": reference["height_offset_mm"],
        "feasible": reference["feasible"],
    }
    plan["prototype_action_names"] = hand.action_names
    plan["prototype_canonical"] = plan["q"]
    plan["action_q"] = prototype_canonical(hand, np.array(reference["q"])).tolist()
    residual = {}
    for digit, (pip_name, dip_name) in {
        1: ("digit_1_flex_1", "digit_1_flex_2"),
        2: ("digit_2_flex_2", "digit_2_flex_3"),
    }.items():
        pip = plan["q"][hand.action_names.index(pip_name)]
        dip = plan["q"][hand.action_names.index(dip_name)]
        residual[digit] = dip - hand.pip_dip_ratio * pip
    plan["distal_residual_rad"] = residual
    plan["metadata"] = model_metadata(hand, args.side, xml, q0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"plan_{args.side}.json").write_text(json.dumps(plan, indent=2))
    print(
        "PLAN",
        json.dumps(
            dict(
                side=args.side,
                feasible=plan["feasible"],
                chosen=plan["chosen"],
                wall_s=plan["wall_s"],
                residual=residual,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

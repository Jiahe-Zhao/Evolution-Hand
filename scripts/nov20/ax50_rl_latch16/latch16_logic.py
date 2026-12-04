"""Pure-python reward and acceptance logic shared by training, evaluation and tests.

No Newton, Warp or torch imports here: this module must stay importable without a
simulator so the physical acceptance contract can be regression-tested directly.
"""
import numpy as np

PENETRATION_LIMIT_MM = 0.8
SELF_CONTACT_LIMIT_N = 1.0
PRE_UNLOCK_LID_LIMIT_DEG = 3.0
LID_OPEN_DEG = 60.0
HOLD_STEPS = 15
UNLOCK_MM = 8.0
SUCCESS_BONUS = 15.0
UNLOCK_BONUS = 5.0
PHYSICAL_FAIL_PENALTY = -20.0

_EPS = 1e-9


def evaluate_acceptance(
    *,
    finite,
    max_penetration_mm,
    max_self_contact_N,
    unlocked_ever,
    pre_unlock_max_lid_deg,
    hold_steps,
    lid_deg,
):
    """Return the shared physical + task acceptance verdict.

    Boundaries are inclusive on the safe side: 0.8 mm penetration and 1.0 N
    self contact still pass, while a 3.0 deg pre-unlock lid angle fails.
    """
    physical_reasons = []
    if not bool(finite):
        physical_reasons.append('nonfinite')
    if float(max_penetration_mm) > PENETRATION_LIMIT_MM + _EPS:
        physical_reasons.append('penetration')
    if float(max_self_contact_N) > SELF_CONTACT_LIMIT_N + _EPS:
        physical_reasons.append('self_contact')

    task_reasons = []
    if not bool(unlocked_ever):
        task_reasons.append('not_unlocked')
    if float(pre_unlock_max_lid_deg) >= PRE_UNLOCK_LID_LIMIT_DEG - _EPS:
        task_reasons.append('pre_unlock_lid')
    if int(hold_steps) < HOLD_STEPS:
        task_reasons.append('hold')
    if float(lid_deg) < LID_OPEN_DEG - _EPS:
        task_reasons.append('lid_angle')

    physical_ok = not physical_reasons
    task_success = not task_reasons
    return {
        'passed': bool(physical_ok and task_success),
        'physical_ok': bool(physical_ok),
        'task_success': bool(task_success),
        'reasons': physical_reasons + task_reasons,
        'physical_reasons': physical_reasons,
        'task_reasons': task_reasons,
    }


def latch16_reward(
    *,
    act,
    bolt_mm,
    lid_deg,
    prev_bolt_mm,
    prev_lid_deg,
    prev_dist_bolt,
    dist_bolt,
    prev_dist_lid,
    dist_lid,
    unlocked_ever_before,
    unlocked_now,
):
    """Two-stage shaped reward with a one-shot unlock event bonus.

    The +5 unlock bonus fires exactly on the transition from "never unlocked"
    to "unlocked". The old persistent +0.30 ever-unlocked bonus is removed.
    ``act`` is the executed (clipped) action used for the quadratic penalty.
    """
    unlocked_event = bool(unlocked_now and not unlocked_ever_before)
    rew = 0.0
    if not unlocked_ever_before:
        rew += 6.0 * (float(prev_dist_bolt) - float(dist_bolt))
        rew += 0.25 * (float(bolt_mm) - float(prev_bolt_mm))
        rew += 0.04 * max(0.0, float(bolt_mm))
        if unlocked_event:
            rew += UNLOCK_BONUS
    else:
        # No ever-unlocked stay bonus: only lid progress is rewarded.
        if float(lid_deg) < 10.0:
            rew += 4.0 * (float(prev_dist_lid) - float(dist_lid))
        rew += 0.15 * (float(lid_deg) - float(prev_lid_deg))
        rew += 0.02 * float(np.clip(lid_deg, 0.0, 75.0))
        if float(lid_deg) >= LID_OPEN_DEG:
            rew += 1.5

    act = np.asarray(act, dtype=float).ravel()
    rew -= 0.005 * float(np.sum(act * act))
    return float(rew), unlocked_event


def build_eval_configs(
    *,
    seed,
    n,
    rand_xyz_m=0.015,
    rand_rot_rad=0.03,
    rand_finger_rad=0.04,
    mu_range=(0.65, 1.05),
    n_dof=27,
):
    """Build a deterministic list of fixed reset configurations for evaluation."""
    rng = np.random.default_rng(int(seed))
    configs = []
    for _ in range(int(n)):
        configs.append({
            'start_offset_world': rng.uniform(-rand_xyz_m, rand_xyz_m, size=3).astype(np.float64),
            'rot_rad': rng.uniform(-rand_rot_rad, rand_rot_rad, size=3).astype(np.float64),
            'finger_rad': rng.uniform(-rand_finger_rad, rand_finger_rad, size=n_dof - 6).astype(np.float64),
            'mu': float(rng.uniform(mu_range[0], mu_range[1])),
        })
    return configs

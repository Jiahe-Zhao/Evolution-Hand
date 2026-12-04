"""Standalone frozen-policy evaluation for the AX50 latch16 task.

Loads a checkpoint produced by train_dapg_ppo.py (or a legacy tactile_dapg_v2
checkpoint), rebuilds the matching observation normalisation, evaluates on a
fixed seeded set of reset configurations and reports the shared physical
acceptance verdict.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from latch16_eval import evaluate_policy, load_policy_checkpoint, make_norm_fn
from latch16_logic import build_eval_configs


def main():
    parser = argparse.ArgumentParser(description='Evaluate a latch16 policy checkpoint.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--episodes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--out', default=None, help='optional JSON output path')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-steps', type=int, default=260)
    parser.add_argument('--rand-xyz-mm', type=float, default=15.0)
    parser.add_argument('--side', default='left')
    args = parser.parse_args()

    ckpt = load_policy_checkpoint(args.checkpoint, device=args.device)
    print(
        f"loaded checkpoint obs_dim={ckpt['obs_dim']} act_dim={ckpt['act_dim']} "
        f"hidden={ckpt['hidden']} use_tactile={ckpt['use_tactile']}",
        flush=True,
    )

    from latch16_env import Latch16TactileEnv

    env = Latch16TactileEnv(
        side=args.side,
        device=args.device,
        control_dt=0.02,
        sim_dt=0.00025,
        max_steps=args.max_steps,
        use_tactile=ckpt['use_tactile'],
        randomize=False,
        seed=args.seed,
    )
    if env.obs_dim != ckpt['obs_dim'] or env.n_dof != ckpt['act_dim']:
        raise SystemExit(
            f"checkpoint/env mismatch: obs {ckpt['obs_dim']} vs {env.obs_dim}, "
            f"act {ckpt['act_dim']} vs {env.n_dof}"
        )

    configs = build_eval_configs(
        seed=args.seed,
        n=args.episodes,
        rand_xyz_m=args.rand_xyz_mm / 1000.0,
        n_dof=env.n_dof,
    )
    norm_fn = make_norm_fn(ckpt['obs_mean'], ckpt['obs_std'], ckpt['use_tactile'])
    summary = evaluate_policy(
        ckpt['policy'],
        env,
        configs,
        norm_fn,
        max_steps=args.max_steps,
        device=args.device,
    )
    summary['checkpoint'] = str(Path(args.checkpoint).resolve())
    summary['seed'] = args.seed
    summary['rand_xyz_mm'] = args.rand_xyz_mm
    summary['acceptance'] = ckpt['meta'].get('acceptance')
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

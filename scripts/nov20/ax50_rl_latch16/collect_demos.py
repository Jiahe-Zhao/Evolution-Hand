"""Parallel auto-collector for diverse, physics-verified AX50 RigidTactile Latch16 demos."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ROOT = SCRIPT_DIR.parents[2]
DEFAULT_OUT_DIR = ROOT / 'outputs' / 'nov20' / 'ax50_rl_latch16_fixed_20261204'


def smooth(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def build_waypoints(init_tip, rng):
    # Subtle waypoint jitter (+/- 1.2 mm) so expert trajectories cover diverse contact paths
    j = lambda s=0.0012: rng.uniform(-s, s, size=3)
    pts = [
        (0.00, init_tip, 'approach_bolt'),
        (0.55, np.array([-0.167, 0.020, 0.112]) + j(0.0015), 'lower_to_bolt'),
        (1.05, np.array([-0.167, 0.020, 0.094]) + j(0.0010), 'push_bolt'),
        (1.55, np.array([-0.167, 0.036, 0.094]) + j(0.0010), 'retract_bolt'),
        (1.85, np.array([-0.133, 0.036, 0.096]) + j(0.0015), 'move_to_pull'),
        (2.15, np.array([-0.133, -0.002, 0.091]) + j(0.0010), 'enter_pull'),
        (2.45, np.array([-0.153, -0.002, 0.092]) + j(0.0010), 'pull_lid'),
    ]
    t0 = 2.45
    for k, ang in enumerate(np.linspace(0.0, 78.0, 11)):
        if k == 0:
            continue
        th = np.deg2rad(ang)
        pos = np.array([
            -0.202 + 0.049 * np.cos(th) - 0.019 * np.sin(th),
            -0.002,
            0.078 + 0.049 * np.sin(th) + 0.020 * np.cos(th),
        ])
        pts.append((t0 + 0.145 * k, pos, 'pull_lid'))
    return pts


def worker_collect(args):
    worker_id, n_target, seed_base, max_steps = args
    from latch16_env import Latch16TactileEnv

    env = Latch16TactileEnv(
        side='left',
        device='cuda:0',
        control_dt=0.02,
        sim_dt=0.00025,
        max_steps=max_steps,
        use_tactile=True,
        randomize=True,
        rand_xyz_m=0.015,
        rand_rot_rad=0.03,
        rand_finger_rad=0.04,
        rand_mu_range=(0.65, 1.05),
        seed=seed_base + worker_id * 1000,
    )
    rng = np.random.default_rng(seed_base + worker_id * 1000 + 7)

    preshape = np.zeros(env.n_dof, dtype=np.float32)
    for digit in (3, 4, 5):
        for joint, val in enumerate((0.45, 0.45, 0.25), 1):
            preshape[env.h.action_names.index(f'digit_{digit}_flex_{joint}')] = val
    i_f1 = env.h.action_names.index('digit_2_flex_1')
    i_f2 = env.h.action_names.index('digit_2_flex_2')
    i_f3 = env.h.action_names.index('digit_2_flex_3')

    episodes = []
    attempts = 0
    while len(episodes) < n_target and attempts < n_target * 3:
        attempts += 1
        # First episode of worker 0 is nominal (unrandomized) anchor; rest are fully randomized!
        is_nominal = (worker_id == 0 and attempts == 1)
        obs = env.reset(randomize=(not is_nominal))
        slow = 1.15 if is_nominal else float(rng.uniform(1.05, 1.35))
        start_tip = env.init_tip_actual + env.start_offset_world
        pts = build_waypoints(start_tip, rng) if not is_nominal else build_waypoints(env.init_tip_actual, np.random.default_rng(0))

        ep_obs, ep_act, ep_rew, ep_next_obs, ep_done = [], [], [], [], []
        hold_target = None
        max_bolt = 0.0
        max_lid = 0.0
        success = False

        for step_i in range(env.max_steps):
            t = step_i * env.control_dt / slow
            des_target = preshape.copy()
            des_target *= smooth(t / 0.35)
            dst = pts[-1][1]
            for (ta, pa, _), (tb, pb, _) in zip(pts, pts[1:]):
                if ta <= t <= tb:
                    u = smooth((t - ta) / max(tb - ta, 1e-6))
                    dst = pa + (pb - pa) * u
                    break

            d_world = dst - env.init_tip_actual
            des_target[0:3] = (env.B_inv @ d_world).astype(np.float32)

            if t >= 2.45:
                u_hook = smooth((t - 2.45) / 1.45)
                des_target[i_f1] = 0.70 * u_hook
                des_target[i_f2] = 0.55 * u_hook
                des_target[i_f3] = 0.40 * u_hook
                d_world = d_world + np.array([-0.062 * u_hook, 0.0, -0.018 * u_hook])
                des_target[0:3] = (env.B_inv @ d_world).astype(np.float32)

            if hold_target is not None:
                des_target = hold_target.copy()

            # Compute exact delta action matching Latch16TactileEnv.step()
            q_now = np.asarray(env.h.observe()["joint_position"], dtype=np.float32)
            act = np.clip((des_target - q_now) / env.act_scale, -1.0, 1.0).astype(np.float32)
            next_obs, rew, done, info = env.step(act)

            ep_obs.append(obs)
            ep_act.append(act)
            ep_rew.append(rew)
            ep_next_obs.append(next_obs)
            ep_done.append(done)
            obs = next_obs

            max_bolt = max(max_bolt, info['bolt_mm'])
            max_lid = max(max_lid, info['lid_deg'])
            if hold_target is None and info['bolt_mm'] > 8.0 and info['lid_deg'] >= 68.0:
                hold_target = env.cur_target.copy()
            if done:
                success = bool(info['success'])
                break

        print(f'[W{worker_id}] att={attempts} nom={is_nominal} mu={env.cur_mu:.2f} off_mm={np.round(env.start_offset_world*1000,1).tolist()} steps={len(ep_obs)} bolt={max_bolt:.1f} lid={max_lid:.1f} -> PASS={success}', flush=True)
        if success:
            episodes.append({
                'obs': np.asarray(ep_obs, dtype=np.float32),
                'act': np.asarray(ep_act, dtype=np.float32),
                'rew': np.asarray(ep_rew, dtype=np.float32),
                'next_obs': np.asarray(ep_next_obs, dtype=np.float32),
                'done': np.asarray(ep_done, dtype=np.bool_),
                'mu': float(env.cur_mu),
                'start_offset_mm': (env.start_offset_world * 1000.0).tolist(),
                'slow': float(slow),
                'max_bolt_mm': float(max_bolt),
                'max_lid_deg': float(max_lid),
            })

    return episodes, attempts


def main():
    parser = argparse.ArgumentParser(description='Collect physics-verified latch16 demos.')
    parser.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--per-worker', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-steps', type=int, default=280)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=args.workers) as pool:
        results = pool.map(
            worker_collect,
            [(w, args.per_worker, args.seed, args.max_steps) for w in range(args.workers)],
        )

    all_eps = []
    total_attempts = 0
    for eps, att in results:
        all_eps.extend(eps)
        total_attempts += att

    if not all_eps:
        print('No demos passed physical acceptance; nothing written.', flush=True)
        return 1

    obs_cat = np.concatenate([e['obs'] for e in all_eps], axis=0)
    act_cat = np.concatenate([e['act'] for e in all_eps], axis=0)
    rew_cat = np.concatenate([e['rew'] for e in all_eps], axis=0)
    next_obs_cat = np.concatenate([e['next_obs'] for e in all_eps], axis=0)
    done_cat = np.concatenate([e['done'] for e in all_eps], axis=0)
    ep_lens = np.asarray([len(e['obs']) for e in all_eps], dtype=np.int32)

    out_npz = out_dir / 'demos_latch16.npz'
    np.savez_compressed(
        out_npz,
        obs=obs_cat,
        act=act_cat,
        rew=rew_cat,
        next_obs=next_obs_cat,
        done=done_cat,
        ep_lens=ep_lens,
    )
    summary = {
        'n_demos': len(all_eps),
        'total_attempts': total_attempts,
        'pass_rate': round(len(all_eps) / max(1, total_attempts), 3),
        'total_transitions': int(len(obs_cat)),
        'mean_ep_len': float(ep_lens.mean()),
        'obs_dim': int(obs_cat.shape[1]),
        'act_dim': int(act_cat.shape[1]),
        'wall_s': round(time.perf_counter() - t0, 1),
        'mu_range': [min(e['mu'] for e in all_eps), max(e['mu'] for e in all_eps)],
        'min_max_lid_deg': min(e['max_lid_deg'] for e in all_eps),
        'max_steps': args.max_steps,
        'seed': args.seed,
    }
    (out_dir / 'demos_summary.json').write_text(json.dumps(summary, indent=2))
    print('=== DEMO COLLECTION COMPLETE ===')
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

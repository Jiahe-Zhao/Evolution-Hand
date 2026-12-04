"""Regression tests for the reviewed latch16 PPO correctness fixes.

Runs without Newton/Warp: the pure reward/acceptance logic and the torch
policy/checkpoint/evaluation helpers are tested against a fake environment.

    python tests/test_latch16_rl.py
    python -m pytest tests/test_latch16_rl.py -q   # if pytest is available
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / 'scripts' / 'nov20' / 'ax50_rl_latch16'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from latch16_logic import (  # noqa: E402
    HOLD_STEPS,
    LID_OPEN_DEG,
    PENETRATION_LIMIT_MM,
    SELF_CONTACT_LIMIT_N,
    build_eval_configs,
    evaluate_acceptance,
    latch16_reward,
)
from latch16_eval import (  # noqa: E402
    ActorCritic,
    evaluate_policy,
    load_policy_checkpoint,
    make_norm_fn,
    save_policy_checkpoint,
)


def good_acceptance(**overrides):
    kw = dict(
        finite=True,
        max_penetration_mm=0.0,
        max_self_contact_N=0.0,
        unlocked_ever=True,
        pre_unlock_max_lid_deg=0.0,
        hold_steps=HOLD_STEPS,
        lid_deg=LID_OPEN_DEG,
    )
    kw.update(overrides)
    return evaluate_acceptance(**kw)


def reward_kwargs(**overrides):
    kw = dict(
        act=np.zeros(2, dtype=np.float32),
        bolt_mm=0.0,
        lid_deg=0.0,
        prev_bolt_mm=0.0,
        prev_lid_deg=0.0,
        prev_dist_bolt=0.0,
        dist_bolt=0.0,
        prev_dist_lid=0.0,
        dist_lid=0.0,
        unlocked_ever_before=False,
        unlocked_now=False,
    )
    kw.update(overrides)
    return kw


class FakeEnv:
    """Minimal deterministic env implementing the latch16 step contract."""

    def __init__(self, obs_dim=6, act_dim=2, max_steps=3, ever_done=True):
        self.obs_dim = obs_dim
        self.n_dof = act_dim
        self.max_steps = max_steps
        self.ever_done = ever_done
        self.steps = 0
        self.last_action = None

    def reset(self, params=None):
        self.steps = 0
        self.last_action = None
        return np.zeros(self.obs_dim, dtype=np.float32)

    def step(self, action):
        self.steps += 1
        self.last_action = np.asarray(action, dtype=np.float32)
        done = self.ever_done and self.steps >= self.max_steps
        acc = {
            'passed': done,
            'task_success': done,
            'physical_ok': True,
            'reasons': [],
        }
        info = {
            'success': done,
            'task_success': done,
            'physical_ok': True,
            'unlocked_ever': done,
            'lid_deg': 60.0 if done else 0.0,
            'bolt_mm': 9.0 if done else 0.0,
            'acceptance': acc,
            'truncated': False,
            'timeout': False,
        }
        obs = np.full(self.obs_dim, float(self.steps), dtype=np.float32)
        return obs, 1.0, done, info


class ActionRatioTests(unittest.TestCase):
    def test_action_ratio_unchanged(self):
        torch.manual_seed(0)
        policy = ActorCritic(8, 3, hidden=16, init_log_std=0.5)
        obs = torch.zeros(256, 8)
        a, lp, val = policy.act(obs, deterministic=False)
        self.assertEqual(tuple(a.shape), (256, 3))
        self.assertEqual(tuple(lp.shape), (256,))
        self.assertEqual(tuple(val.shape), (256,))

        # Raw samples are stored unclipped; execution clipping is separate.
        self.assertTrue(bool((a.abs() > 1.0).any()))
        clip_frac = float((a.abs() > 1.0).float().mean())
        self.assertGreater(clip_frac, 0.0)

        lp_recomputed, _ = policy.log_prob(obs, a)
        self.assertTrue(torch.allclose(lp, lp_recomputed, atol=1e-6))
        ratio = torch.exp(lp_recomputed - lp)
        self.assertTrue(torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6))

        a_exec = torch.clamp(a, -1.0, 1.0)
        self.assertTrue(bool((a_exec != a).any()))
        self.assertTrue(bool((a_exec.abs() <= 1.0).all()))

        mean, _, _ = policy.act(obs, deterministic=True)
        self.assertTrue(bool((mean.abs() <= 1.0).all()))


class UnlockRewardTests(unittest.TestCase):
    def test_unlock_bonus_fires_once(self):
        event_rew, event = latch16_reward(**reward_kwargs(
            bolt_mm=9.0, prev_bolt_mm=0.0, dist_bolt=0.0, prev_dist_bolt=0.0,
            unlocked_now=True, unlocked_ever_before=False,
        ))
        no_event_rew, no_event = latch16_reward(**reward_kwargs(
            bolt_mm=9.0, prev_bolt_mm=0.0,
            unlocked_now=False, unlocked_ever_before=False,
        ))
        self.assertTrue(event)
        self.assertFalse(no_event)
        self.assertAlmostEqual(event_rew - no_event_rew, 5.0, places=6)

        # After unlock: no +5 repeat and no persistent +0.30 stay bonus.
        after_rew, after_event = latch16_reward(**reward_kwargs(
            bolt_mm=9.0, prev_bolt_mm=9.0, lid_deg=0.0, prev_lid_deg=0.0,
            unlocked_now=True, unlocked_ever_before=True,
        ))
        self.assertFalse(after_event)
        self.assertAlmostEqual(after_rew, 0.0, places=9)

        # Re-locking and unlocking again must not re-fire the event bonus.
        relock_rew, relock_event = latch16_reward(**reward_kwargs(
            bolt_mm=9.0, prev_bolt_mm=0.0, lid_deg=0.0, prev_lid_deg=0.0,
            unlocked_now=True, unlocked_ever_before=True,
        ))
        self.assertFalse(relock_event)
        self.assertAlmostEqual(relock_rew, 0.0, places=9)

    def test_action_penalty_uses_executed_action(self):
        rew, _ = latch16_reward(**reward_kwargs(
            act=np.array([1.0, 0.5], dtype=np.float32),
        ))
        self.assertAlmostEqual(rew, -0.005 * (1.0 + 0.25), places=9)


class AcceptanceTests(unittest.TestCase):
    def test_acceptance_baseline_passes(self):
        acc = good_acceptance()
        self.assertTrue(acc['passed'])
        self.assertTrue(acc['physical_ok'])
        self.assertTrue(acc['task_success'])
        self.assertEqual(acc['reasons'], [])

    def test_penetration_boundary_and_failure(self):
        self.assertTrue(good_acceptance(max_penetration_mm=PENETRATION_LIMIT_MM)['physical_ok'])
        acc = good_acceptance(max_penetration_mm=PENETRATION_LIMIT_MM + 0.01)
        self.assertFalse(acc['physical_ok'])
        self.assertIn('penetration', acc['physical_reasons'])

    def test_self_contact_boundary_and_failure(self):
        self.assertTrue(good_acceptance(max_self_contact_N=SELF_CONTACT_LIMIT_N)['physical_ok'])
        acc = good_acceptance(max_self_contact_N=SELF_CONTACT_LIMIT_N + 0.01)
        self.assertFalse(acc['physical_ok'])
        self.assertIn('self_contact', acc['physical_reasons'])

    def test_nonfinite_fails(self):
        acc = good_acceptance(finite=False)
        self.assertFalse(acc['physical_ok'])
        self.assertIn('nonfinite', acc['physical_reasons'])

    def test_pre_unlock_lid_boundary_and_failure(self):
        self.assertTrue(good_acceptance(pre_unlock_max_lid_deg=2.99)['task_success'])
        acc = good_acceptance(pre_unlock_max_lid_deg=3.0)
        self.assertFalse(acc['task_success'])
        self.assertIn('pre_unlock_lid', acc['task_reasons'])

    def test_hold_boundary_and_failure(self):
        self.assertTrue(good_acceptance(hold_steps=HOLD_STEPS)['task_success'])
        acc = good_acceptance(hold_steps=HOLD_STEPS - 1)
        self.assertFalse(acc['task_success'])
        self.assertIn('hold', acc['task_reasons'])

    def test_lid_boundary_and_failure(self):
        self.assertTrue(good_acceptance(lid_deg=LID_OPEN_DEG)['task_success'])
        acc = good_acceptance(lid_deg=LID_OPEN_DEG - 0.01)
        self.assertFalse(acc['task_success'])
        self.assertIn('lid_angle', acc['task_reasons'])

    def test_not_unlocked_fails(self):
        acc = good_acceptance(unlocked_ever=False)
        self.assertFalse(acc['task_success'])
        self.assertIn('not_unlocked', acc['task_reasons'])


class EvalCheckpointTests(unittest.TestCase):
    def _make_policy(self):
        torch.manual_seed(7)
        return ActorCritic(6, 2, hidden=16, init_log_std=-1.0)

    def test_save_load_roundtrip_and_legacy(self):
        policy = self._make_policy()
        obs_mean = np.arange(6, dtype=np.float32) * 0.1
        obs_std = np.ones(6, dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'policy.pt'
            save_policy_checkpoint(
                path, policy, obs_mean, obs_std, True,
                hidden=16, eval_success_rate=0.5, iter=3,
            )
            loaded = load_policy_checkpoint(path)
            self.assertEqual(loaded['obs_dim'], 6)
            self.assertEqual(loaded['act_dim'], 2)
            self.assertEqual(loaded['hidden'], 16)
            self.assertTrue(loaded['use_tactile'])
            self.assertEqual(loaded['meta']['eval_success_rate'], 0.5)
            self.assertEqual(loaded['meta']['acceptance']['penetration_limit_mm'], 0.8)
            for k, v in policy.state_dict().items():
                self.assertTrue(torch.equal(v.cpu(), loaded['policy'].state_dict()[k].cpu()))

            # Legacy checkpoint: only model + obs stats + use_tactile.
            legacy_path = Path(d) / 'legacy.pt'
            torch.save({
                'model': policy.state_dict(),
                'obs_mean': obs_mean,
                'obs_std': obs_std,
                'use_tactile': True,
            }, legacy_path)
            legacy = load_policy_checkpoint(legacy_path)
            self.assertEqual(legacy['obs_dim'], 6)
            self.assertEqual(legacy['act_dim'], 2)
            self.assertEqual(legacy['hidden'], 16)
            self.assertTrue(legacy['use_tactile'])

    def test_evaluation_is_frozen_and_deterministic(self):
        policy = self._make_policy()
        before = {k: v.clone() for k, v in policy.state_dict().items()}
        configs = build_eval_configs(seed=5, n=3, n_dof=6)
        norm_fn = make_norm_fn(np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32), True)

        first = evaluate_policy(policy, FakeEnv(), configs, norm_fn, max_steps=10, device='cpu')
        second = evaluate_policy(policy, FakeEnv(), configs, norm_fn, max_steps=10, device='cpu')

        for k, v in before.items():
            self.assertTrue(torch.equal(v, policy.state_dict()[k]))
        self.assertEqual(first['success_rate'], second['success_rate'])
        self.assertEqual(first['results'], second['results'])
        self.assertEqual(first['episodes'], 3)
        self.assertAlmostEqual(first['success_rate'], 1.0)

    def test_evaluate_marks_timeout(self):
        policy = self._make_policy()
        norm_fn = make_norm_fn(np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32), True)
        summary = evaluate_policy(
            policy, FakeEnv(ever_done=False), build_eval_configs(seed=1, n=1, n_dof=6),
            norm_fn, max_steps=3, device='cpu',
        )
        self.assertEqual(summary['episodes'], 1)
        self.assertTrue(summary['results'][0]['timeout'])
        self.assertEqual(summary['results'][0]['steps'], 3)
        self.assertFalse(summary['results'][0]['success'])

    def test_build_eval_configs_deterministic(self):
        a = build_eval_configs(seed=11, n=4, n_dof=27)
        b = build_eval_configs(seed=11, n=4, n_dof=27)
        c = build_eval_configs(seed=12, n=4, n_dof=27)
        for ca, cb in zip(a, b):
            np.testing.assert_array_equal(ca['start_offset_world'], cb['start_offset_world'])
            np.testing.assert_array_equal(ca['rot_rad'], cb['rot_rad'])
            np.testing.assert_array_equal(ca['finger_rad'], cb['finger_rad'])
            self.assertEqual(ca['mu'], cb['mu'])
        self.assertFalse(np.array_equal(a[0]['start_offset_world'], c[0]['start_offset_world']))
        self.assertEqual(a[0]['finger_rad'].shape, (27 - 6,))
        self.assertTrue(0.65 <= a[0]['mu'] <= 1.05)


if __name__ == '__main__':
    unittest.main(verbosity=2)

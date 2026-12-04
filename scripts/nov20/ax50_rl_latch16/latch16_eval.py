"""Policy definition, checkpoint IO and frozen independent evaluation for latch16.

Torch/numpy only (no Newton): training imports this module, the standalone
evaluation CLI uses it, and the unit tests exercise it with a fake environment.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

OBS_PREV_ACT_SLICE = (85, 112)
TACTILE_TAIL = 32
OBS_CLIP = 8.0


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_log_std=-1.8):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def forward(self, obs):
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.5, 0.2))
        val = self.critic(obs).squeeze(-1)
        return mean, std, val

    def act(self, obs, deterministic=False):
        """Sample raw (unclipped) actions and their matching log probabilities.

        Execution clipping happens in the environment / rollout loop, so the
        stored log probability always belongs to the stored action.
        """
        mean, std, val = self.forward(obs)
        if deterministic:
            return mean, torch.zeros_like(val), val
        dist = Normal(mean, std)
        a = dist.sample()
        lp = dist.log_prob(a).sum(-1)
        return a, lp, val

    def log_prob(self, obs, actions):
        mean, std, val = self.forward(obs)
        dist = Normal(mean, std)
        return dist.log_prob(actions).sum(-1), val


def make_norm_fn(obs_mean, obs_std, use_tactile):
    """Observation normalisation identical to the training loop."""
    obs_mean = np.asarray(obs_mean, dtype=np.float32)
    obs_std = np.asarray(obs_std, dtype=np.float32)

    def norm_fn(x):
        xc = np.array(x, dtype=np.float32, copy=True)
        xc[..., OBS_PREV_ACT_SLICE[0]:OBS_PREV_ACT_SLICE[1]] = 0.0
        if not use_tactile:
            xc[..., -TACTILE_TAIL:] = 0.0
        return np.clip((xc - obs_mean) / obs_std, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    return norm_fn


def save_policy_checkpoint(
    path,
    policy,
    obs_mean,
    obs_std,
    use_tactile,
    *,
    hidden=None,
    **extra,
):
    payload = {
        'model': policy.state_dict(),
        'obs_mean': np.asarray(obs_mean, dtype=np.float32),
        'obs_std': np.asarray(obs_std, dtype=np.float32),
        'use_tactile': bool(use_tactile),
        'obs_dim': int(policy.obs_dim),
        'act_dim': int(policy.act_dim),
        'hidden': int(hidden if hidden is not None else policy.hidden),
        'action_clip': (-1.0, 1.0),
        'acceptance': {
            'penetration_limit_mm': 0.8,
            'self_contact_limit_N': 1.0,
            'pre_unlock_lid_limit_deg': 3.0,
            'lid_open_deg': 60.0,
            'hold_steps': 15,
        },
    }
    payload.update(extra)
    path = str(path)
    torch.save(payload, path)
    return payload


def load_policy_checkpoint(path, device='cpu'):
    """Load new or legacy checkpoints; legacy ones only carry model/obs stats."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    model = ckpt['model']
    obs_mean = np.asarray(ckpt['obs_mean'], dtype=np.float32)
    obs_std = np.asarray(ckpt['obs_std'], dtype=np.float32)
    obs_dim = int(ckpt.get('obs_dim', obs_mean.shape[0]))
    act_dim = int(ckpt.get('act_dim', model['log_std'].shape[0]))
    hidden = int(ckpt.get('hidden', model['actor.0.weight'].shape[0]))
    init_log_std = float(model['log_std'].detach().mean().item())
    policy = ActorCritic(obs_dim, act_dim, hidden=hidden, init_log_std=init_log_std)
    policy.load_state_dict(model)
    policy.to(device)
    policy.eval()
    return {
        'policy': policy,
        'obs_mean': obs_mean,
        'obs_std': obs_std,
        'use_tactile': bool(ckpt.get('use_tactile', True)),
        'obs_dim': obs_dim,
        'act_dim': act_dim,
        'hidden': hidden,
        'meta': {k: v for k, v in ckpt.items() if k != 'model'},
    }


def evaluate_policy(
    policy,
    env,
    configs,
    norm_fn,
    *,
    max_steps=None,
    device='cpu',
):
    """Evaluate a policy on fixed reset configs without touching its weights.

    Actions are the deterministic mean, clipped to the execution range. Success
    comes from the environment's shared ``acceptance`` verdict.
    """
    device = torch.device(device)
    was_training = policy.training
    policy.eval()
    results = []
    try:
        for cfg in configs:
            obs = env.reset(params=cfg)
            ep_return = 0.0
            steps = 0
            done = False
            hit_step_limit = False
            info = {}
            while not done:
                x = np.asarray(obs, dtype=np.float32)[None]
                ot = torch.as_tensor(norm_fn(x)[0], dtype=torch.float32, device=device)
                with torch.no_grad():
                    mean, _, _ = policy(ot)
                    action = torch.clamp(mean, -1.0, 1.0).squeeze(0).cpu().numpy()
                obs, rew, done, info = env.step(action)
                ep_return += float(rew)
                steps += 1
                if not done and max_steps is not None and steps >= int(max_steps):
                    hit_step_limit = True
                    break
            acc = info.get('acceptance') or {}
            success = bool(info.get('success', acc.get('passed', False)))
            task_success = bool(info.get('task_success', acc.get('task_success', success)))
            physical_ok = bool(info.get('physical_ok', acc.get('physical_ok', True)))
            timeout = bool(info.get('truncated', info.get('timeout', not done)) or hit_step_limit)
            results.append({
                'success': success,
                'task_success': task_success,
                'physical_ok': physical_ok,
                'unlocked_ever': bool(info.get('unlocked_ever', False)),
                'lid_deg': float(info.get('lid_deg', 0.0)),
                'bolt_mm': float(info.get('bolt_mm', 0.0)),
                'return': float(ep_return),
                'max_penetration_mm': float(info.get('max_penetration_mm', 0.0)),
                'max_self_contact_N': float(info.get('max_self_contact_N', 0.0)),
                'max_hand_contact_N': float(info.get('max_hand_contact_N', 0.0)),
                'hold_duration_s': float(info.get('hold_duration_s', 0.0)),
                'steps': int(steps),
                'timeout': timeout,
                'reasons': list(acc.get('reasons', [])),
            })
    finally:
        policy.train(was_training)

    n = max(1, len(results))
    summary = {
        'episodes': len(results),
        'success_rate': float(np.mean([r['success'] for r in results])) if results else 0.0,
        'task_success_rate': float(np.mean([r['task_success'] for r in results])) if results else 0.0,
        'physical_fail_rate': float(np.mean([not r['physical_ok'] for r in results])) if results else 0.0,
        'unlock_rate': float(np.mean([r['unlocked_ever'] for r in results])) if results else 0.0,
        'timeout_rate': float(np.mean([r['timeout'] for r in results])) if results else 0.0,
        'mean_return': float(np.mean([r['return'] for r in results])) if results else 0.0,
        'mean_steps': float(np.mean([r['steps'] for r in results])) if results else 0.0,
        'n': n,
        'results': results,
    }
    return summary

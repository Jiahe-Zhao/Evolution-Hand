#!/usr/bin/env bash
set -e
PY=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${EVOLUTION_DATA:-$ROOT/.local-data}
echo "=== [P0-PPO V3] Starting nut15 (512 envs, 1200 iters) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_multi9_p0.py" --scene nut15 --num-envs 512 --iters 1200 --seed 303
echo "=== [P0-PPO V3] Starting fruit02 (512 envs, 800 iters) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_multi9_p0.py" --scene fruit02 --num-envs 512 --iters 800 --seed 303
echo "=== [P0-PPO V3] ALL DONE ==="

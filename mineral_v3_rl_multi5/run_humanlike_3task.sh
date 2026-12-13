#!/usr/bin/env bash
set -e
PY=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${EVOLUTION_DATA:-$ROOT/.local-data}
BASE=$DATA/mineral_v3_rl_multi5/runs_humanlike

echo "=== [HUMANLIKE 1/3] latch16 (1024 envs, 500 iters, P0 + posture reg) ==="
"$PY" -u "$ROOT/mineral_v3_rl_latch16/train_ppo_latch16_humanlike.py" \
  --num-envs 1024 --iters 500 --lr 3e-4 --seed 601 \
  --out-dir $DATA/mineral_v3_rl_latch16/runs_humanlike/latch16

echo "=== [HUMANLIKE 2/3] handle13 Stage 1 (512 envs, 400 iters, anti-launch 20-step hold) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene handle13 --num-envs 512 --iters 400 --lr 3e-4 --pen-coef 0.0 --seed 602 \
  --out-dir "$BASE/handle13_s1"

echo "=== [HUMANLIKE 2/3] handle13 Stage 2 (512 envs, 250 iters, physics polish) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene handle13 --num-envs 512 --iters 250 --lr 1e-4 --pen-coef 0.5 --seed 603 \
  --resume "$BASE/handle13_s1/ckpt_best.pt" \
  --out-dir "$BASE/handle13_s2"

echo "=== [HUMANLIKE 3/3] fruit02 Stage 1 (512 envs, 400 iters, anti-launch 20-step hold) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene fruit02 --num-envs 512 --iters 400 --lr 3e-4 --pen-coef 0.0 --seed 604 \
  --out-dir "$BASE/fruit02_s1"

echo "=== [HUMANLIKE 3/3] fruit02 Stage 2 (512 envs, 250 iters, physics polish) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene fruit02 --num-envs 512 --iters 250 --lr 1e-4 --pen-coef 0.6 --seed 605 \
  --resume "$BASE/fruit02_s1/ckpt_best.pt" \
  --out-dir "$BASE/fruit02_s2"

echo "=== [HUMANLIKE 3-TASK] ALL DONE ==="

#!/usr/bin/env bash
set -e
PY=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${EVOLUTION_DATA:-$ROOT/.local-data}
BASE=$DATA/mineral_v3_rl_multi5/runs_p0_2stage

for SC in nut15 fruit02; do
  echo "=== [2-STAGE] $SC Stage 1: SR Lock (pen_coef=0.0, 400 iters, lr=3e-4) ==="
  "$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_multi9_p0.py" \
    --scene "$SC" --num-envs 512 --iters 400 --lr 3e-4 --pen-coef 0.0 --seed 401 \
    --out-dir "$BASE/${SC}_s1"

  echo "=== [2-STAGE] $SC Stage 2: Physics Polish (pen_coef=0.6, 350 iters, lr=1e-4) ==="
  "$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_multi9_p0.py" \
    --scene "$SC" --num-envs 512 --iters 350 --lr 1e-4 --pen-coef 0.6 --seed 402 \
    --resume "$BASE/${SC}_s1/ckpt_best.pt" \
    --out-dir "$BASE/${SC}_s2"
done
echo "=== [2-STAGE] ALL DONE ==="

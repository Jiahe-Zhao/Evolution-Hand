#!/usr/bin/env bash
set -e
PY=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${EVOLUTION_DATA:-$ROOT/.local-data}
BASE=$DATA/mineral_v3_rl_multi5/runs_p0_2stage

echo "=== [STAGE 3] fruit02 Polish (pen_coef=1.0, 400 iters, lr=6e-5) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_multi9_p0.py" \
  --scene fruit02 --num-envs 512 --iters 400 --lr 6e-5 --pen-coef 1.0 --seed 501 \
  --resume "$BASE/fruit02_s2/ckpt_best.pt" \
  --out-dir "$BASE/fruit02_s3"

echo "=== [STAGE 3] nut15 Polish (pen_coef=0.8, 600 iters, lr=8e-5) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_multi9_p0.py" \
  --scene nut15 --num-envs 512 --iters 600 --lr 8e-5 --pen-coef 0.8 --seed 502 \
  --resume "$BASE/nut15_s2/ckpt_best.pt" \
  --out-dir "$BASE/nut15_s3"

echo "=== [STAGE 3] ALL DONE ==="

#!/usr/bin/env bash
set -e
PY=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${EVOLUTION_DATA:-$ROOT/.local-data}
BASE=$DATA/mineral_v3_rl_multi5/runs_humanlike_v2

echo "=== [HL-V2] handle13 Stage 1 (350 iters, hook-hold SR) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene handle13 --num-envs 512 --iters 350 --lr 3e-4 --pen-coef 0.0 --seed 701 \
  --out-dir "$BASE/handle13_s1"

echo "=== [HL-V2] handle13 Stage 2 (350 iters, pen_coef=2.0 strict <0.6mm polish) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene handle13 --num-envs 512 --iters 350 --lr 8e-5 --pen-coef 2.0 --seed 702 \
  --resume "$BASE/handle13_s1/ckpt_best.pt" \
  --out-dir "$BASE/handle13_s2"

echo "=== [HL-V2] fruit02 Stage 1 (400 iters, opposing pinch-hold SR) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene fruit02 --num-envs 512 --iters 400 --lr 3e-4 --pen-coef 0.0 --seed 703 \
  --out-dir "$BASE/fruit02_s1"

echo "=== [HL-V2] fruit02 Stage 2 (300 iters, pen_coef=1.5 strict polish) ==="
"$PY" -u "$ROOT/mineral_v3_rl_multi5/train_ppo_humanlike.py" \
  --scene fruit02 --num-envs 512 --iters 300 --lr 8e-5 --pen-coef 1.5 --seed 704 \
  --resume "$BASE/fruit02_s1/ckpt_best.pt" \
  --out-dir "$BASE/fruit02_s2"

echo "=== [HL-V2] ALL DONE ==="

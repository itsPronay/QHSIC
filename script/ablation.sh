#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Spectral-branch ablation for SpecDelta ('new' model).
# Trains + evaluates spectral = none | attn | delta over several seeds.
#
# Usage:
#   bash script/ablation.sh                 # defaults below
#   DATASET=Indian EPOCHS=200 bash script/ablation.sh
#   EXTRA="--augment --gamma 0.98" bash script/ablation.sh
# Then average OA/AA/Kappa per variant across seeds (e.g. from wandb or the logs).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

DATASET=${DATASET:-UP}
EPOCHS=${EPOCHS:-100}
SEEDS=(${SEEDS:-0 1 2 3 4})
VARIANTS=(none attn delta)
EXTRA=${EXTRA:-}

mkdir -p logs
for sp in "${VARIANTS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    tag="new_${sp}_${DATASET}_s${seed}"
    echo "=== ${tag}"
    python train.py --model new --dataset "$DATASET" --spectral "$sp" --seed "$seed" \
        --epoch "$EPOCHS" $EXTRA | tee "logs/${tag}_train.log"
    python eval.py  --model new --dataset "$DATASET" --spectral "$sp" --seed "$seed" \
        $EXTRA | tee "logs/${tag}_eval.log"
  done
done

echo
echo "OA per run:"
grep -H "^OA:" logs/new_*_"${DATASET}"_s*_eval.log | sed 's/_eval.log:OA:/  OA=/' | sed 's#logs/##'

#!/bin/bash
# Reproduce the Mars comparison in run/results (SpecDelta conv stem vs MViT).
# Leak-free protocol: 20 train + 20 validation pixels per class (validation NOT in test),
# 100 epochs, Adam 1e-3, ExponentialLR gamma 0.99, flip/rot90 augmentation for every model,
# test score from the best-validation checkpoint.
#   bash run/run_mars.sh                 # all datasets, seeds 0-2
#   DATASETS="UP" SEEDS="0" bash run/run_mars.sh
set -euo pipefail
cd "$(dirname "$0")"
DATASETS=${DATASETS:-"UP NF HC"}
SEEDS=${SEEDS:-"0 1 2"}
THREADS=${THREADS:-4}
COMMON="--per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads $THREADS"
mkdir -p logs results
for s in $SEEDS; do for D in $DATASETS; do
  for spec in "conv_raw|--model new --stem conv --pca 0" "mvit_pca30|--model mvit --pca 30" "mvit_raw|--model mvit --pca 0"; do
    tag=${spec%%|*}; args=${spec#*|}
    echo "=== ${D} ${tag} seed ${s}"
    python3 run_exp.py --dataset "$D" --seed "$s" $COMMON $args --out results/my_results.jsonl | tee "logs/${D}_${tag}_s${s}.log"
  done
done; done
python3 summarize.py results/my_results.jsonl

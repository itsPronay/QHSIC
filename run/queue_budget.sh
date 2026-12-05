#!/bin/bash
# Label-budget curve (5/10/30/40/50 labelled px per class; 20 is the main setting): MarsLite and
# SpectralFormer on raw bands, same protocol (20 val px/class disjoint from test), seeds 0-2.
# Starts after the PCA-analysis queue; 2 runs at a time.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
while pgrep -f queue_pca_analysis.sh > /dev/null; do sleep 60; done
for n in 5 10 30 40 50; do for s in 0 1 2; do for d in UP NF HC; do for m in new sf; do
  if [ -f results/budget_results.jsonl ] && grep -q "\"dataset\": \"$d\", \"model\": \"$m\".*\"seed\": $s, \"per_class\": $n," results/budget_results.jsonl; then continue; fi
  while [ "$(pgrep -fc 'python3 run_exp.py')" -ge 2 ]; do sleep 20; done
  extra=$([ "$m" = new ] && echo "--model new --stem conv" || echo "--model sf")
  python3 run_exp.py --dataset $d --seed $s --per_class $n --val_per_class 20 --epochs 100 --gamma 0.99 --augment --pca 0 --threads 1 $extra --save_model /tmp/b.pt --out results/budget_results.jsonl > logs_raw/${d}_${m}_n${n}_s${s}.log 2>&1 &
  sleep 5
done; done; done; done
wait

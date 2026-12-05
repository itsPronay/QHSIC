#!/bin/bash
# MarsLite ablations on raw bands (Mars UP/NF/HC), same protocol as the main runs; 2 at a time.
# Skips runs already in results/raw_results.jsonl.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
common="--per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --pca 0 --threads 1 --model new --stem conv"
for s in 0 1 2; do for d in UP NF HC; do for v in no_gauss no_mask no_gate; do
  if [ -f results/raw_results.jsonl ] && grep -q "\"dataset\": \"$d\".*\"variant\": \"$v\".*\"seed\": $s," results/raw_results.jsonl; then continue; fi
  while [ "$(pgrep -fc 'python3 run_exp.py')" -ge 2 ]; do sleep 20; done
  python3 run_exp.py --dataset $d --seed $s $common --$v --save_model /tmp/abl.pt --out results/raw_results.jsonl > logs_raw/${d}_abl_${v}_s${s}.log 2>&1 &
  sleep 5
done; done; done
wait

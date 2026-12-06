#!/bin/bash
cd "$(dirname "$0")"; export OMP_WAIT_POLICY=PASSIVE
for n in 5; do for d in UP NF HC; do
  while [ "$(pgrep -fc 'python3 run_exp.py')" -ge 3 ]; do sleep 10; done
  python3 run_exp.py --dataset $d --seed 0 --per_class $n --val_per_class 20 --epochs 100 --gamma 0.99 --augment --pca 0 --threads 1 --model new --stem conv --no_mask --bandparam --save_model /tmp/bpz_${d}_${n}.pt --out results/bp_local_zero.jsonl > logs_raw/${d}_bpz_n${n}_s0.log 2>&1 &
  sleep 3
done; done; wait

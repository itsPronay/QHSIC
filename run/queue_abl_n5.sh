#!/bin/bash
# Do the Gaussian prior / gate matter when labels are scarcer? Ablation at 5 labels/class vs final MarsLite.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
C="--per_class 5 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --pca 0 --threads 1 --model new --stem conv --no_mask"
for s in 0 1 2; do for d in UP NF HC; do for v in "" "--no_gauss" "--no_gate"; do
  tag=${v:-final}; tag=${tag#--}
  grep -q "\"dataset\": \"$d\".*\"variant\": \"$( [ -z "$v" ] && echo no_mask || ([ "$v" = "--no_gauss" ] && echo no_gauss+no_mask || echo no_mask+no_gate))\".*\"seed\": $s, \"per_class\": 5," results/abl_n5.jsonl 2>/dev/null && continue
  while [ "$(pgrep -fc 'python3 run_exp.py')" -ge 2 ]; do sleep 15; done
  python3 run_exp.py --dataset $d --seed $s $C $v --save_model /tmp/n5.pt --out results/abl_n5.jsonl > logs_raw/${d}_abl5_${tag}_s${s}.log 2>&1 &
  sleep 3
done; done; done
wait

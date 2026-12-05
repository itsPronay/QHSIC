#!/bin/bash
# Final MarsLite = no neighbour masking (--no_mask). Reruns everything that used the masked model.
# Order: ablations vs final, seed-0 maps, label budget (MarsLite + remaining SpectralFormer), PCA analysis. 2 at a time.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
C="--val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1"
run() { # out log args...
  local out=$1 log=$2; shift 2
  while [ "$(pgrep -fc 'python3 run_exp.py')" -ge 2 ]; do sleep 20; done
  python3 run_exp.py "$@" --out $out > $log 2>&1 &
  sleep 5
}
have() { [ -f "$1" ] && grep -q "$2" "$1"; }
# A: ablations relative to the final model
for s in 0 1 2; do for d in UP NF HC; do for v in no_gauss no_gate; do
  var=$([ $v = no_gauss ] && echo "no_gauss+no_mask" || echo "no_mask+no_gate")
  have results/raw_results.jsonl "\"dataset\": \"$d\".*\"variant\": \"$var\".*\"seed\": $s," && continue
  run results/raw_results.jsonl logs_raw/${d}_final_${v}_s${s}.log --dataset $d --seed $s --per_class 20 --pca 0 $C --model new --stem conv --no_mask --$v --save_model /tmp/f.pt
done; done; done
# B: seed-0 maps of the final model
for d in UP NF HC; do
  run results/final_maps.jsonl logs_raw/${d}_final_map_s0.log --dataset $d --seed 0 --per_class 20 --pca 0 $C --model new --stem conv --no_mask --save_pred results/maps/${d}_new_s0.npy --save_model /tmp/f.pt
done
# C: label budget
for n in 5 10 30 40 50; do for s in 0 1 2; do for d in UP NF HC; do
  have results/budget_results.jsonl "\"dataset\": \"$d\", \"model\": \"new\", \"variant\": \"no_mask\".*\"seed\": $s, \"per_class\": $n," || \
    run results/budget_results.jsonl logs_raw/${d}_final_n${n}_s${s}.log --dataset $d --seed $s --per_class $n --pca 0 $C --model new --stem conv --no_mask --save_model /tmp/f.pt
  have results/budget_results.jsonl "\"dataset\": \"$d\", \"model\": \"sf\".*\"seed\": $s, \"per_class\": $n," || \
    run results/budget_results.jsonl logs_raw/${d}_sf_n${n}_s${s}.log --dataset $d --seed $s --per_class $n --pca 0 $C --model sf --save_model /tmp/f.pt
done; done; done
# D: input preprocessing for the final model
for w in 1 0; do for s in 0 1 2; do for d in UP NF HC; do
  run results/new_results.jsonl logs2/${d}_final_pca30w${w}_s${s}.log --dataset $d --seed $s --per_class 20 --pca 30 --pca_whiten $w $C --model new --stem conv --no_mask --save_model /tmp/f.pt
done; done; done
wait

#!/bin/bash
# After the ablations: the remaining whitened / plain PCA-30 runs of MViT and MarsLite
# (preprocessing analysis in the TGRS paper). Same protocol; 2 at a time.
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
while pgrep -f queue_abl_raw.sh > /dev/null; do sleep 60; done
common="--per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --pca 30 --threads 1"
while read D m w s; do
  while [ "$(pgrep -fc 'python3 run_exp.py')" -ge 2 ]; do sleep 20; done
  extra=$([ "$m" = new ] && echo "--model new --stem conv" || echo "--model mvit")
  python3 run_exp.py --dataset $D --seed $s $common --pca_whiten $w $extra --save_model /tmp/pca_${D}_${m}_${w}_${s}.pt --out results/new_results.jsonl > logs2/${D}_${m}_pca30w${w}_s${s}.log 2>&1 &
  sleep 5
done < pca_need.txt
wait

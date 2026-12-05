export OMP_WAIT_POLICY=PASSIVE
slot(){ while [ $(pgrep -fc "python3 run_exp.py") -ge 2 ]; do sleep 11; done; }
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/NF_ours_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/HC_ours_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/HC_sf_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/HC_mf_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/UP_ours_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/UP_sf_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/UP_mf_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/NF_ours_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/NF_sf_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/NF_mf_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/HC_ours_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/HC_sf_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/HC_mf_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/UP_ours_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/UP_sf_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/UP_mf_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/NF_ours_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/NF_sf_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/NF_mf_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --out results/new_results.jsonl > logs2/HC_ours_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model sf --out results/new_results.jsonl > logs2/HC_sf_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model mf --out results/new_results.jsonl > logs2/HC_mf_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/UP_abl_no_gauss_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/UP_abl_no_mask_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/UP_abl_no_gate_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/NF_abl_no_gauss_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/NF_abl_no_mask_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/NF_abl_no_gate_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/HC_abl_no_gauss_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/HC_abl_no_mask_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/HC_abl_no_gate_pca30_s0.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/UP_abl_no_gauss_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/UP_abl_no_mask_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/UP_abl_no_gate_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/NF_abl_no_gauss_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/NF_abl_no_mask_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/NF_abl_no_gate_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/HC_abl_no_gauss_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/HC_abl_no_mask_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/HC_abl_no_gate_pca30_s1.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/UP_abl_no_gauss_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/UP_abl_no_mask_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/UP_abl_no_gate_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/NF_abl_no_gauss_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/NF_abl_no_mask_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/NF_abl_no_gate_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gauss --out results/new_results.jsonl > logs2/HC_abl_no_gauss_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_mask --out results/new_results.jsonl > logs2/HC_abl_no_mask_pca30_s2.log 2>&1 &
sleep 4
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --pca 30 --model new --stem conv --no_gate --out results/new_results.jsonl > logs2/HC_abl_no_gate_pca30_s2.log 2>&1 &
sleep 4
while pgrep -f "python3 run_exp.py" >/dev/null; do sleep 10; done; echo Q3_DONE

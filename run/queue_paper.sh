export OMP_WAIT_POLICY=PASSIVE
slot(){ while [ $(pgrep -fc "python3 run_exp.py") -ge 2 ]; do sleep 10; done; }
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/UP_sf_pca30_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/UP_mf_pca30_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/UP_sf_raw_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/UP_mf_raw_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/NF_sf_pca30_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/NF_mf_pca30_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/NF_sf_raw_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/NF_mf_raw_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/HC_sf_pca30_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/HC_mf_pca30_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/HC_sf_raw_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/HC_mf_raw_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/UP_sf_pca30_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/UP_mf_pca30_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/UP_sf_raw_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/UP_mf_raw_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/NF_sf_pca30_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/NF_mf_pca30_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/NF_sf_raw_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/NF_mf_raw_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/HC_sf_pca30_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/HC_mf_pca30_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/HC_sf_raw_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/HC_mf_raw_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/UP_sf_pca30_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/UP_mf_pca30_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/UP_sf_raw_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/UP_mf_raw_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/NF_sf_pca30_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/NF_mf_pca30_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/NF_sf_raw_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/NF_mf_raw_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 30 --out results/new_results.jsonl > logs2/HC_sf_pca30_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 30 --out results/new_results.jsonl > logs2/HC_mf_pca30_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model sf --pca 0 --out results/new_results.jsonl > logs2/HC_sf_raw_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model mf --pca 0 --out results/new_results.jsonl > logs2/HC_mf_raw_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/UP_abl_nogauss_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/UP_abl_nomask_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/UP_abl_nogate_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/NF_abl_nogauss_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/NF_abl_nomask_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/NF_abl_nogate_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/HC_abl_nogauss_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/HC_abl_nomask_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 0 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/HC_abl_nogate_s0.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/UP_abl_nogauss_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/UP_abl_nomask_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/UP_abl_nogate_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/NF_abl_nogauss_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/NF_abl_nomask_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/NF_abl_nogate_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/HC_abl_nogauss_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/HC_abl_nomask_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 1 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/HC_abl_nogate_s1.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/UP_abl_nogauss_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/UP_abl_nomask_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset UP --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/UP_abl_nogate_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/NF_abl_nogauss_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/NF_abl_nomask_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset NF --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/NF_abl_nogate_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gauss --out results/new_results.jsonl > logs2/HC_abl_nogauss_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_mask --out results/new_results.jsonl > logs2/HC_abl_nomask_s2.log 2>&1 &
sleep 3
slot; python3 run_exp.py --dataset HC --seed 2 --per_class 20 --val_per_class 20 --epochs 100 --gamma 0.99 --augment --threads 1 --model new --stem conv --pca 0 --no_gate --out results/new_results.jsonl > logs2/HC_abl_nogate_s2.log 2>&1 &
sleep 3
while pgrep -f "python3 run_exp.py" >/dev/null; do sleep 10; done; echo Q_DONE

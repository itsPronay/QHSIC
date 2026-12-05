# Mars HSI comparison: SpecDelta (`--model new`) vs MViT

Leak-free comparison on the three Mars CRISM scenes (UP = Utopia Planitia, NF = Nili Fossae,
HC = Holden Crater). All numbers in `results/` were produced by `run_exp.py` with the
protocol below, on CPU.

## Protocol (identical for every model)

- Per-band z-score over the whole image; **raw bands** (`--pca 0`) or PCA-30 (`--pca 30`).
- **20 training pixels per class** (seeded) and **20 validation pixels per class taken from the
  remaining pixels and removed from the test set**. The test set is every other labelled pixel.
  (`utils/data_prepare.choose_train_and_test` in this repo takes the validation pixels *from*
  the test set by default, so best-val selection there sees test pixels. Use `--disjoint_valid`
  in `train.py` / `eval.py` for the leak-free split.)
- 100 epochs, Adam lr 1e-3, weight decay 1e-4, ExponentialLR gamma 0.99, batch 64.
- Flip / rot90 augmentation for **every** model (MViT included).
- Test score from the **best-validation checkpoint** (strict improvement, as in `train.py`).
- 15 × 15 patches, seeds 0, 1, 2.

## Results (OA / AA / Kappa, mean ± std over 3 seeds)

| Dataset | Model | OA | AA | Kappa | Params |
|---|---|---|---|---|---|
| UP | **SpecDelta, conv stem, raw** | **94.99 ± 2.95** | **96.28 ± 1.27** | **92.98 ± 4.13** | 147K |
| UP | MViT, raw | 93.23 ± 2.69 | 95.96 ± 1.60 | 90.52 ± 3.77 | 2140K |
| UP | MViT, PCA-30 | 89.31 ± 1.25 | 92.97 ± 1.00 | 85.20 ± 1.72 | 288K |
| NF | **SpecDelta, conv stem, raw** | **96.87 ± 1.00** | **96.27 ± 0.41** | **96.04 ± 1.26** | 146K |
| NF | MViT, raw | 95.16 ± 0.71 | 93.29 ± 0.30 | 93.88 ± 0.88 | 2108K |
| NF | MViT, PCA-30 | 88.18 ± 1.16 | 88.86 ± 1.44 | 85.17 ± 1.46 | 288K |
| HC | **SpecDelta, conv stem, raw** | **96.26 ± 1.34** | **95.81 ± 2.18** | **94.53 ± 1.94** | 147K |
| HC | MViT, raw | 95.55 ± 2.01 | 95.09 ± 2.14 | 93.53 ± 2.84 | 2177K |
| HC | MViT, PCA-30 | 89.52 ± 3.45 | 91.60 ± 1.62 | 84.82 ± 4.86 | 288K |

Paired per-seed OA difference, SpecDelta (conv stem, raw) minus baseline:

- vs MViT PCA-30: wins **9 / 9**, mean **+7.04** (min +4.00, max +10.75)
- vs MViT raw: wins **7 / 9**, mean **+1.40** (min −0.85, max +3.02); the two losses are on HC

Compute per 15 × 15 patch (one forward pass): SpecDelta conv stem ≈ 78 MFLOPs,
MViT raw ≈ 550–568 MFLOPs, MViT PCA-30 ≈ 81 MFLOPs.

Single-seed extras on UP (seed 0): SpecDelta conv stem with PCA-30 = 91.90 OA (vs 97.94 raw);
SpecDelta **delta stem**, raw = 90.25 OA, and about 10× slower to train than the conv stem.

## Files

- `run_exp.py`: the runner (data split, training, best-val selection, exact fast evaluation).
- `run_mars.sh`: reproduces the table (`DATASETS="UP" SEEDS="0" bash run/run_mars.sh` for one run).
- `summarize.py`: mean ± std and paired wins from a results `.jsonl`.
- `results/mars_results.jsonl`, `results/mars_results.csv`: every run (29), with per-class accuracy in the jsonl.
- `results/summary.txt`: output of `summarize.py` on those results.
- `logs/`: training logs of every run.

## Reproduce one row with the repo scripts

```bash
python train.py --model new --stem conv --spectral none --pca_band 0 --augment --gamma 0.99 \
    --dataset UP --seed 0 --disjoint_valid --val_num 20
python eval.py  --model new --stem conv --spectral none --pca_band 0 --gamma 0.99 \
    --dataset UP --seed 0 --disjoint_valid --val_num 20 --wandb_mode disabled
```

The repo scripts differ from `run_exp.py` in details (their own data pipeline and seeding),
so exact numbers will differ; the protocol is the same.

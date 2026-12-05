# EPNet — Engram–Parallax Network for Mars HSI classification

Working draft. Results, my assessment and next steps are kept up to date here.

## Idea in one paragraph
Two 2026 LLM methods, each aimed at a separate physical problem in hyperspectral classification:

| Branch | 2026 method | HSI problem it targets |
|---|---|---|
| **Spectral** | **Engram**: conditional memory via hashed n-gram lookup (DeepSeek, Jan 2026) | Mineral identity is carried by **local absorption features**, short band patterns. A hashed, content-addressed table works as a **learnable spectral library** (in the spirit of the USGS/CRISM libraries) at O(1) cost. |
| **Spatial** | **Parallax**: parameterized local linear attention (Zuo et al., arXiv 2605.29157, May 2026; builds on LLA, ICLR 2026) | Softmax attention is a **local-constant kernel smoother**, biased at the edge of the data, so mixed and boundary pixels get pulled towards the neighbourhood class. Parallax adds a learned local-linear correction. |

The fusion and training choices follow the reference papers (CPFormer, MMFormer, EDB-Net, DBTSFN, MASSFormer and others):
center-pixel query, Gaussian distance bias, conv stem, cross-weighted multiplicative fusion, and auxiliary branch heads.

## Architecture (`model.py`)
```
center 3x3 mean spectrum (all L bands) ──► band segments (g=8) ──► embed + pos
                                              │
                         Spectral Engram:  windows of n∈{2,3} segments
                         → mean-removed, L2-normalised shape → sign-LSH (4 heads × 10 bits)
                         → hashed lookup into 8 learned tables (4096 × 32)
                         → context gate σ(<h, k(m)>) → + depthwise conv → added to tokens
                                              │
                                      2 × transformer block → mean pool → f_spe

13×13×PCA30 patch ──► 1×1 conv + depthwise 3×3 (stem) + pos
                                              │
                       2 × Parallax block:  o_i = Σ_j p_ij (1 + ρ_i·k̄_i − ρ_i·k_j) v_j,
                       ρ_i = g_h · RMSNorm(W_R x_i)  (g_h = 0 at init → exactly softmax)
                       p_ij includes a learnable 2-D Gaussian distance bias
                                              │
                                      center token → f_spa

f_spa' = f_spa ⊙ σ(W f_spe) + f_spa ;  f_spe' = f_spe ⊙ σ(W f_spa) + f_spe
logits = Linear(LN([f_spa', f_spe']))    + aux heads on f_spa, f_spe (loss weight 0.3 each)
```
About 1.25M parameters, of which about 1.05M are Engram lookup tables. Only 8 rows are read per segment, so the compute cost is close to the 0.16M-parameter base model.

## Protocol (`run.py`)
This follows the **MMFormer protocol (TGRS 2026)** on HyMars (CRISM): HC, NF and UP.
- **10 labeled pixels per class** for training; all remaining labeled pixels are the test set.
- Per-band z-score, then PCA-30 (whitened) for the spatial branch. The spectral branch gets the full z-scored spectrum (3×3 mean).
- 13×13 patches, flip/rot90 augmentation, 200 epochs, batch 16, **AdamW** (lr 1e-3, wd 0.05, one-cycle).
  Muon was tried once, because the Parallax paper reports its gain depends on Muon. On HC with seed 42 it gave OA 72.48, against 88.68 with AdamW, so it was **dropped**. All results use AdamW.
- Metrics: OA, AA, κ, per-class accuracy, boundary-pixel and interior OA, mean Parallax correction size at boundary vs. interior pixels, and mean Engram gate value.

Variants: `full`, `no_engram`, `no_parallax`, and `base` (neither Engram nor Parallax).

```bash
python run.py --dataset HC --variants full,no_engram,no_parallax,base --seed 42
```
Data: put `Holden*.mat`, `NiliFossae*.mat` and `Utopia*.mat` (HyMars, from scidb.cn, the same links as `utils/download_dataset.py`) in `data/`.

## Results
_Pending: first run with seed 42 in progress._

Reference: MMFormer reports mean OA over 10 seeds of **HC 92.40 / NF 86.02 / UP 89.38**.

## Assessment
_Will be written after the first results._

## Next steps
_Will be written after the first results._

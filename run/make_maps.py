"""
Classification-map figures for the TGRS paper: one figure per scene with
(a) false-colour composite, (b) ground truth, then one map per model (seed-0 run, predictions on
every labelled pixel, unlabelled pixels black). Inputs: results/maps/{D}_{model}_s0.npy.
Output: ../paper/common/figs/maps_{D}.pdf (+ .png preview).
"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_exp as R

OUT = os.path.join(HERE, "..", "paper", "common", "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
MODELS = [("ssftt", "SSFTT"), ("sf", "SpectralFormer"), ("mvit", "MViT"), ("mf", "MASSFormer"),
          ("capsvit", "CapsViT"), ("hybridformer", "HybridFormer"), ("mctgcl", "MCTGCL"),
          ("mmformer", "MMFormer"), ("new", "MarsLite (ours)")]
# 9 distinct, colour-blind-friendlier class colours (Okabe-Ito + extras); index 0 = background
PAL = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#FFFFFF", "#999999"]
RGB_FRAC = (0.75, 0.45, 0.15)          # band positions (fraction of the band axis) for R, G, B


def false_colour(X):
    C = X.shape[2]; idx = [int(f * (C - 1)) for f in RGB_FRAC]
    rgb = X[:, :, idx].astype(np.float64)
    for i in range(3):
        lo, hi = np.percentile(rgb[:, :, i], (2, 98)); rgb[:, :, i] = np.clip((rgb[:, :, i] - lo) / (hi - lo + 1e-12), 0, 1)
    return rgb, idx


def main(d):
    X, y = R.load(d, 0)
    K = int(y.max()); cmap = ListedColormap(PAL[:K + 1])
    rgb, idx = false_colour(X)
    panels = [("False colour", rgb, None), ("Ground truth", y, None)]
    for m, lab in MODELS:
        p = os.path.join(HERE, "results", "maps", f"{d}_{m}_s0.npy")
        if os.path.exists(p):
            mp = np.load(p); lab_px = y > 0
            oa = 100 * float((mp[lab_px] == y[lab_px]).mean())
            panels.append((lab, mp, oa))
        else:
            panels.append((lab, None, None))
    ncol = 6; nrow = int(np.ceil((len(panels) + 1) / ncol))
    H, W = y.shape; pw = 7.16 / ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.16, nrow * (pw * H / W + 0.28)))
    axes = axes.ravel()
    for i, (lab, img, oa) in enumerate(panels):
        ax = axes[i]; ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_linewidth(0.4)
        if img is None:
            ax.text(0.5, 0.5, "pending", ha="center", va="center", transform=ax.transAxes)
        elif img.ndim == 3:
            ax.imshow(img, interpolation="nearest")
        else:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=K, interpolation="nearest")
        letter = "(" + chr(ord("a") + i) + ") "
        ax.set_xlabel(letter + lab + (f"\nOA {oa:.2f}%" if oa is not None else ("\n" if i > 1 else "")), labelpad=2, linespacing=1.1)
    for ax in axes[len(panels):]:
        ax.axis("off")
    lax = axes[len(panels)]
    lax.legend(handles=[Patch(facecolor=PAL[c], edgecolor="0.3", linewidth=0.3, label=f"C{c}") for c in range(1, K + 1)],
               loc="center", ncol=2 if K > 5 else 1, frameon=False, handlelength=1.2, columnspacing=0.8, title=d)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.06, wspace=0.04, hspace=0.32)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"maps_{d}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    json.dump({"bands_rgb": idx}, open(os.path.join(OUT, f"maps_{d}_bands.json"), "w"))
    print(d, "bands", idx, "panels with data:", sum(p[1] is not None for p in panels))


if __name__ == "__main__":
    for d in (sys.argv[1:] or ["UP", "NF", "HC"]):
        main(d)

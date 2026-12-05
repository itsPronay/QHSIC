"""
Figures for the papers, from the results files:
  acc_vs_cost.pdf  - mean OA over UP/NF/HC (20 labels/class) vs MFLOPs per pixel; marker area ~ params
  label_budget.pdf - OA vs labelled pixels per class (5..50), one panel per scene
Output: ../paper/common/figs/
"""
import json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper", "common", "figs")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400})
DS = ["UP", "NF", "HC"]
NAME = {"ssftt": "SSFTT", "sf": "SpectralFormer", "mvit": "MViT", "mf": "MASSFormer", "capsvit": "CapsViT",
        "hybridformer": "HybridFormer", "mctgcl": "MCTGCL", "mmformer": "MMFormer", "new": "MarsLite"}
FOCAL, GREY = "#C0392B", "#6B6B6B"


def load(files):
    out = {}
    for f in files:
        p = os.path.join(HERE, "results", f)
        for l in (open(p) if os.path.exists(p) else []):
            r = json.loads(l)
            if r.get("pca", 0) != 0 or r["epochs"] != 100:
                continue
            if r["model"] == "new" and (r.get("stem") != "conv" or (r.get("variant") or "full") != "no_mask"):
                continue
            out.setdefault((r["dataset"], r["model"], r["per_class"]), {})[r["seed"]] = r["OA"]
    return out


R = load(["mars_results.jsonl", "raw_results.jsonl", "kaggle_raw.jsonl", "budget_results.jsonl"])
FL = json.load(open(os.path.join(HERE, "results", "flops_all_pca0.json")))

# ------------------------------------------------------------ accuracy vs cost
fig, ax = plt.subplots(figsize=(3.5, 2.6))
pts = []
for m in NAME:
    key = "ours" if m == "new" else m
    oas = [np.mean(list(R[(d, m, 20)].values())) for d in DS if (d, m, 20) in R and len(R[(d, m, 20)]) == 3]
    if len(oas) != 3:
        continue
    x, y, p = FL[f"UP_{key}_pca0"], float(np.mean(oas)), FL[f"params_{key}_pca0"]
    pts.append((m, x, y, p))
    ax.scatter(x, y, s=10 + 25 * np.sqrt(p / 1e5), c=FOCAL if m == "new" else GREY,
               alpha=0.9 if m == "new" else 0.6, edgecolors="none", zorder=3)
OFF = {"mvit": (6, -12), "ssftt": (-8, 6), "sf": (6, 2), "new": (-4, 7), "mf": (6, -4),
       "hybridformer": (6, 2), "mctgcl": (-10, 7), "mmformer": (6, -10), "capsvit": (6, 2)}
HA = {"ssftt": "right", "mctgcl": "right", "new": "center"}
for m, x, y, p in pts:
    ax.annotate(f"{NAME[m]} ({p/1e6:.2f}M)", (x, y), xytext=OFF.get(m, (5, 3)), textcoords="offset points", fontsize=6.5,
                ha=HA.get(m, "left"), color=FOCAL if m == "new" else "0.25")
ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000]); ax.set_xticklabels(["50", "100", "200", "500", "1k", "2k", "5k"]); ax.minorticks_off(); ax.set_xlabel("MFLOPs per pixel (UP, 432 bands)"); ax.set_ylabel("Mean OA over UP, NF, HC (%)")
ax.text(0.02, 0.03, "↑ higher, ← cheaper = better", transform=ax.transAxes, fontsize=6.5, color="0.4")
ax.margins(x=0.3, y=0.15)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "acc_vs_cost.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "acc_vs_cost.png"), bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------ label budget
BUD = [5, 10, 20, 30, 40, 50]
STY = {"new": (FOCAL, "o", "-"), "sf": ("#2E86C1", "s", "--"), "mvit": ("#7D7D7D", "^", ":")}
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2), sharey=False)
for ax, d in zip(axes, DS):
    for m, (c, mk, ls) in STY.items():
        xs, mu, sd = [], [], []
        for n in BUD:
            v = list(R.get((d, m, n), {}).values())
            if len(v):
                xs.append(n); mu.append(np.mean(v)); sd.append(np.std(v, ddof=1) if len(v) > 1 else 0)
        if xs:
            mu, sd = np.array(mu), np.array(sd)
            ax.plot(xs, mu, color=c, marker=mk, ls=ls, lw=1.1, ms=3.5, label=NAME[m])
            ax.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
    ax.set_title(d, loc="left", fontsize=8); ax.set_xticks(BUD); ax.set_xlabel("Labeled pixels per class")
axes[0].set_ylabel("OA (%)")
axes[-1].legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(OUT, "label_budget.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "label_budget.png"), bbox_inches="tight")
plt.close(fig)
print("figures:", [m for m, *_ in pts], "budget points:", sum(1 for k in R if k[2] != 20))

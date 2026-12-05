"""Summarize results.jsonl: mean ± std per dataset and model, and per-seed paired wins."""
import json, sys
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results.jsonl")]
BASE = {"mvit": "MViT", "sf": "SpectralFormer", "mf": "MassFormer"}
def name(r):
    if r["model"] == "new":
        v = r.get("variant", "full")
        n = f"SpecDelta-{r['stem']}" + ("" if v == "full" else f"[{v}]")
    else:
        n = BASE[r["model"]]
    return n + ("-raw" if r["pca"] == 0 else f"-PCA{r['pca']}")
by = {}
for r in rows:
    by.setdefault((r["dataset"], name(r)), {})[r["seed"]] = r

print(f"{'dataset':4s} {'model':22s} {'n':>2s} {'OA':>14s} {'AA':>14s} {'Kappa':>14s} {'params':>8s}")
for (d, m), runs in sorted(by.items()):
    v = np.array([[x["OA"], x["AA"], x["Kappa"]] for x in runs.values()])
    p = list(runs.values())[0]["params"]
    cells = [f"{v[:, i].mean():6.2f} ± {v[:, i].std(ddof=1) if len(v) > 1 else 0:4.2f}" for i in range(3)]
    print(f"{d:4s} {m:22s} {len(v):2d} {cells[0]:>14s} {cells[1]:>14s} {cells[2]:>14s} {p/1e3:7.0f}K")

print("\npaired per-seed OA difference, SpecDelta-conv-raw minus baseline:")
for base in ["MViT-PCA30", "MViT-raw", "SpectralFormer-PCA30", "SpectralFormer-raw", "MassFormer-PCA30", "MassFormer-raw"]:
    diffs = []
    for d in sorted({k[0] for k in by}):
        a, b = by.get((d, "SpecDelta-conv-raw"), {}), by.get((d, base), {})
        for s in sorted(set(a) & set(b)):
            diffs.append((d, s, a[s]["OA"] - b[s]["OA"]))
    if diffs:
        dd = np.array([x[2] for x in diffs])
        wins = int((dd > 0).sum())
        print(f"  vs {base:12s}: wins {wins}/{len(dd)}, mean {dd.mean():+.2f}, min {dd.min():+.2f}, max {dd.max():+.2f}  "
              + " ".join(f"{d}s{s}:{x:+.2f}" for d, s, x in diffs))

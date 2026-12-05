"""
Spectral-only probe: how much class information survives PCA-30?
For each dataset and seed (same split as run_exp.py), fit a logistic-regression classifier
on single-pixel spectra (no spatial context) of the 20 training pixels per class, using
(a) all z-scored raw bands and (b) the first 30 whitened principal components, and score
it on the test pixels. Also report the variance kept by 30 components.
Writes results/spectral_probe.json
"""
import json, os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_exp as R

out = {}
for d in ["UP", "NF", "HC"]:
    X, y = R.load(d, 0)
    H, W, C = X.shape
    flat = X.reshape(-1, C)
    pca = PCA(n_components=30, whiten=True, random_state=0).fit(flat)
    Z = pca.transform(flat).reshape(H, W, 30)
    res = {"var_kept_30": float(pca.explained_variance_ratio_.sum()), "raw": [], "pca30": []}
    for seed in (0, 1, 2):
        coords, labels, tr, va, te = R.split(y, 20, seed, 0, 20)
        for name, F in (("raw", X), ("pca30", Z)):
            xtr = F[coords[tr, 0], coords[tr, 1]]; xte = F[coords[te, 0], coords[te, 1]]
            sc = StandardScaler().fit(xtr)
            clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(xtr), labels[tr])
            p = clf.predict(sc.transform(xte))
            oa, aa, k, _ = R.metrics(labels[te], p, int(labels.max() + 1))
            res[name].append(dict(seed=seed, OA=round(oa, 2), AA=round(aa, 2), Kappa=round(k, 2)))
    out[d] = res
    print(d, "var kept by 30 PCs: %.4f" % res["var_kept_30"],
          "| raw OA %.2f" % np.mean([r["OA"] for r in res["raw"]]),
          "| PCA-30 OA %.2f" % np.mean([r["OA"] for r in res["pca30"]]), flush=True)
json.dump(out, open(os.path.join(HERE, "results", "spectral_probe.json"), "w"), indent=1)

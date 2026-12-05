"""Spectral-only linear probe OA versus number of principal components (seeds 0-2).
Writes results/pca_curve.json"""
import json, os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_exp as R
KS = [5, 10, 20, 30, 50, 100, 200]
out = {}
for d in ["UP", "NF", "HC"]:
    X, y = R.load(d, 0); H, W, C = X.shape; flat = X.reshape(-1, C)
    pca = PCA(n_components=max(KS), random_state=0).fit(flat)
    Zall = pca.transform(flat)
    res = {"k": KS + [C], "var": [float(pca.explained_variance_ratio_[:k].sum()) for k in KS] + [1.0], "oa": []}
    for k in KS + [C]:
        F = X if k == C else Zall[:, :k].reshape(H, W, k)
        accs = []
        for seed in (0, 1, 2):
            coords, labels, tr, va, te = R.split(y, 20, seed, 0, 20)
            xtr = F[coords[tr, 0], coords[tr, 1]]; xte = F[coords[te, 0], coords[te, 1]]
            sc = StandardScaler().fit(xtr)
            p = LogisticRegression(max_iter=3000).fit(sc.transform(xtr), labels[tr]).predict(sc.transform(xte))
            accs.append(R.metrics(labels[te], p, int(labels.max() + 1))[0])
        res["oa"].append([float(np.mean(accs)), float(np.std(accs, ddof=1))])
        print(d, k, "%.2f" % np.mean(accs), flush=True)
    out[d] = res
json.dump(out, open(os.path.join(HERE, "results", "pca_curve.json"), "w"), indent=1)

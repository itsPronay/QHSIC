"""Disentangle PCA information loss from whitening: linear probe on
(a) raw bands, (b) PCA-k scores without whitening or rescaling, (c) PCA-k whitened.
No StandardScaler, so (b) with all components equals (a) up to a rotation."""
import json, os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_exp as R
out = {}
for d in ["UP", "NF", "HC"]:
    X, y = R.load(d, 0); H, W, C = X.shape; flat = X.reshape(-1, C)
    pca = PCA(n_components=30, random_state=0).fit(flat)
    P = pca.transform(flat); Pw = P / np.sqrt(pca.explained_variance_)
    feats = {"raw": X, "pca30_unwhitened": P.reshape(H, W, 30), "pca30_whitened": Pw.reshape(H, W, 30)}
    res = {}
    for name, F in feats.items():
        accs = []
        for seed in (0, 1, 2):
            coords, labels, tr, va, te = R.split(y, 20, seed, 0, 20)
            xtr = F[coords[tr, 0], coords[tr, 1]]; xte = F[coords[te, 0], coords[te, 1]]
            p = LogisticRegression(max_iter=5000).fit(xtr, labels[tr]).predict(xte)
            accs.append(R.metrics(labels[te], p, int(labels.max() + 1))[0])
        res[name] = [float(np.mean(accs)), float(np.std(accs, ddof=1))]
    out[d] = res; print(d, {k: round(v[0], 2) for k, v in res.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "results", "pca_probe_whitening.json"), "w"), indent=1)

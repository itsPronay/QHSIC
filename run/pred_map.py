"""Prediction map (class+1 on every labelled pixel, 0 elsewhere) from a saved checkpoint,
for models whose runs are already done (raw bands, patch 15)."""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_exp as R
ap = argparse.ArgumentParser()
ap.add_argument("--dataset"); ap.add_argument("--model"); ap.add_argument("--ckpt"); ap.add_argument("--out")
ap.add_argument("--pca", type=int, default=0); ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(a.threads)
X, y = R.load(a.dataset, a.pca); P = 15; r = P // 2
Xp = np.pad(X, ((r, r), (r, r), (0, 0)), mode="reflect")
coords = np.argwhere(y > 0); labels = y[y > 0] - 1; K, C = int(labels.max() + 1), X.shape[2]
model = R.make_mvit(C, K) if a.model == "mvit" else R.SpecDelta(C, K, patch=P, stem="conv", spectral="none", stem_tokens=24)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
p = R.predict(model, a.model, Xp, coords, np.arange(len(labels)), P)
m = np.zeros(y.shape, np.uint8); m[coords[:, 0], coords[:, 1]] = p + 1
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.save(a.out, m)
print(a.dataset, a.model, "OA on all labelled px", round(100 * float((p == labels).mean()), 2))

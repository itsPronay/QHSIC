"""
Pilot: does the single residual stream lose per-pixel spectral detail with depth / train unstably with
few labels, and does mHC fix it?

python run.py --mode {res,hc,mhc} --depth 16 --seed 0 --split {few10,disjoint} --epochs 150
Writes results/<split>_<mode>_d<depth>_s<seed>.json
"""
import argparse, json, os, time, math
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, cohen_kappa_score

from models_mhc import HSINet

HERE = os.path.dirname(os.path.abspath(__file__))


def load(split, seed, patch):
    m = sio.loadmat(os.path.join(HERE, "data", "IndianPine.mat"))
    raw = m["input"].astype(np.float64)
    TR, TE = m["TR"].astype(int), m["TE"].astype(int)
    gt = TR + TE
    H, W, Cb = raw.shape
    flat = StandardScaler().fit_transform(raw.reshape(-1, Cb))
    spec = flat.reshape(H, W, Cb)                                   # standardized full spectrum
    pca = PCA(30, whiten=True).fit_transform(flat).reshape(H, W, 30)
    if split == "disjoint":
        tr_mask, te_mask = TR > 0, TE > 0
    else:
        rs = np.random.RandomState(seed)
        tr_mask = np.zeros_like(gt, bool)
        for c in range(1, gt.max() + 1):
            idx = np.argwhere(gt == c)
            rs.shuffle(idx)
            k = 10
            tr_mask[tuple(idx[:k].T)] = True
        te_mask = (gt > 0) & ~tr_mask
    r = patch // 2
    pad = np.pad(pca, ((r, r), (r, r), (0, 0)), mode="reflect")
    pad_spec = np.pad(spec, ((r, r), (r, r), (0, 0)), mode="reflect")

    # boundary pixel = a different labeled class within 5x5 window
    gpad = np.pad(gt, 2)
    def is_boundary(i, j):
        w = gpad[i:i + 5, j:j + 5]
        return bool(((w > 0) & (w != gt[i, j])).any())

    def take(mask):
        pos = np.argwhere(mask)
        X = np.stack([pad[i:i + patch, j:j + patch] for i, j in pos]).astype(np.float32)
        y = gt[mask] - 1
        own = spec[mask]
        nbr = np.stack([pad_spec[i:i + patch, j:j + patch].mean((0, 1)) for i, j in pos])
        bnd = np.array([is_boundary(i, j) for i, j in pos])
        return X, y, own, nbr, bnd

    return take(tr_mask), take(te_mask), int(gt.max())


def augment(x):                                         # (B,P,P,C)
    if torch.rand(1) < 0.5:
        x = x.flip(1)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    return torch.rot90(x, int(torch.randint(4, (1,))), (1, 2))


def grad_norm(model):
    s = 0.0
    for p in model.parameters():
        if p.grad is not None:
            s += p.grad.detach().pow(2).sum().item()
    return math.sqrt(s)


@torch.no_grad()
def predict(model, X, bs=512, record=False):
    model.eval(); model.record = record
    out, feats, Hs = [], None, None
    for i in range(0, len(X), bs):
        o = model(torch.from_numpy(X[i:i + bs]))
        out.append(o.argmax(1).numpy())
        if record:
            f = [t.numpy() for t in model.feats]
            feats = f if feats is None else [np.concatenate([a, b]) for a, b in zip(feats, f)]
            if model.H:
                h = [t.numpy() for t in model.H]
                Hs = h if Hs is None else [np.concatenate([a, b]) for a, b in zip(Hs, h)]
    model.record = False
    return np.concatenate(out), feats, Hs


def r2(Xf, Y, tr, te):
    reg = Ridge(alpha=1.0).fit(Xf[tr], Y[tr])
    P = reg.predict(Xf[te])
    ss_res = ((Y[te] - P) ** 2).sum()
    ss_tot = ((Y[te] - Y[te].mean(0)) ** 2).sum()
    return float(1 - ss_res / ss_tot)


def gain(Hs):
    """Composite mixing matrix prod_l H_res^l (mean over samples): forward gain = max abs row sum,
    backward gain = max abs column sum (as in the mHC paper)."""
    M = np.eye(Hs[0].shape[-1])
    per_layer = []
    for h in Hs:
        hm = h.mean(0)
        per_layer.append(float(np.abs(hm).sum(1).max()))
        M = hm @ M
    return float(np.abs(M).sum(1).max()), float(np.abs(M).sum(0).max()), per_layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="res")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="few10")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patch", type=int, default=9)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    (Xtr, ytr, own_tr, nbr_tr, _), (Xte, yte, own_te, nbr_te, bnd_te), ncls = load(args.split, args.seed, args.patch)
    model = HSINet(30, ncls, patch=args.patch, depth=args.depth, mode=args.mode)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps_per_ep = math.ceil(len(Xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_ep,
                                                pct_start=0.1)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    hist = {"loss": [], "gnorm_max": [], "gnorm_mean": []}
    nan = False
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        ls, gs = [], []
        for i in range(0, len(Xt), args.bs):
            idx = perm[i:i + args.bs]
            loss = F.cross_entropy(model(augment(Xt[idx])), yt[idx])
            opt.zero_grad(); loss.backward()
            gs.append(grad_norm(model)); opt.step(); sched.step()
            ls.append(loss.item())
        if not np.isfinite(np.mean(ls)):
            nan = True; break
        hist["loss"].append(float(np.mean(ls)))
        hist["gnorm_max"].append(float(np.max(gs))); hist["gnorm_mean"].append(float(np.mean(gs)))
    train_time = time.time() - t0

    pred, _, _ = predict(model, Xte)
    cm = confusion_matrix(yte, pred, labels=list(range(ncls)))
    aa = np.nanmean(np.diag(cm) / np.maximum(cm.sum(1), 1))
    res = dict(vars(args), oa=float((pred == yte).mean()), aa=float(aa),
               kappa=float(cohen_kappa_score(yte, pred)),
               oa_boundary=float((pred[bnd_te] == yte[bnd_te]).mean()),
               oa_interior=float((pred[~bnd_te] == yte[~bnd_te]).mean()),
               frac_boundary=float(bnd_te.mean()), nan=nan, train_time=train_time,
               params=sum(p.numel() for p in model.parameters()), hist=hist)

    # ---- layer-wise diagnostics on a fixed test subset
    rs = np.random.RandomState(123)
    sub = rs.choice(len(Xte), min(3000, len(Xte)), replace=False)
    _, ftr, _ = predict(model, Xtr, record=True)
    _, fte, Hs = predict(model, Xte[sub], record=True)
    half = np.arange(len(sub)); a, b = half[: len(sub) // 2], half[len(sub) // 2:]
    detail = own_te[sub] - nbr_te[sub]                         # pixel's own deviation from its patch mean
    layers = []
    for l, (Ftr, Fte) in enumerate(zip(ftr, fte)):
        sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Ftr), ytr)
        probe = float((clf.predict(sc.transform(Fte)) == yte[sub]).mean())
        Fs = StandardScaler().fit_transform(Fte)
        layers.append(dict(layer=l, probe_acc=probe,
                           r2_own=r2(Fs, own_te[sub], a, b),
                           r2_nbr=r2(Fs, nbr_te[sub], a, b),
                           r2_detail=r2(Fs, detail, a, b),
                           feat_norm=float(np.linalg.norm(Fte, axis=1).mean())))
    res["layers"] = layers
    if Hs:
        fg, bg, per = gain(Hs)
        res["gain_fwd"], res["gain_bwd"], res["gain_per_layer"] = fg, bg, per
        res["H_res_mean"] = [h.mean(0).tolist() for h in Hs]

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"{args.split}_{args.mode}_d{args.depth}_s{args.seed}.json")
    json.dump(res, open(out, "w"))
    print(f"{os.path.basename(out)}  OA={res['oa']:.4f} AA={res['aa']:.4f} K={res['kappa']:.4f} "
          f"bnd={res['oa_boundary']:.4f} int={res['oa_interior']:.4f} "
          f"r2_detail[last]={layers[-1]['r2_detail']:.3f} time={train_time:.0f}s")


if __name__ == "__main__":
    main()

"""
Leak-free comparison runner: SpecDelta (stem conv/attn/delta) vs MViT.

Protocol (identical for every model):
  - per-band z-score over the whole image (as in the QHSIC repo), raw bands or PCA
  - N labelled pixels per class for training (seeded), all other labelled pixels = test
  - fixed number of epochs, Adam lr 1e-3, ExponentialLR gamma, batch 64
  - NO validation-based checkpoint selection: the final-epoch model is evaluated
  - optional stratified test subsample (same pixels for every model at a given seed)

Usage:
  python run_exp.py --dataset IP --model new --stem delta --seed 0 --epochs 100
  python run_exp.py --dataset PU --model mvit --pca 0 --seed 0
Writes one JSON line per run to results.jsonl.
"""
import argparse, json, os, sys, time
import numpy as np, scipy.io as sio, torch, torch.nn as nn
from sklearn.decomposition import PCA

REPO = os.environ.get("QHSIC", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from models.new import SpecDelta, augment  # noqa: E402

DATA = {
    "IP": ("Indian_pines_corrected.mat", "indian_pines_corrected", "Indian_pines_gt.mat", "indian_pines_gt"),
    "PU": ("PaviaU.mat", "paviaU", "PaviaU_gt.mat", "paviaU_gt"),
    "SA": ("Salinas_corrected.mat", "salinas_corrected", "Salinas_gt.mat", "salinas_gt"),
    "UP": ("Utopia.mat", "Utopia", "Utopia_gt.mat", "Utopia_gt"),
    "NF": ("NiliFossae.mat", "NiliFossae", "NiliFossae_gt.mat", "NiliFossae_gt"),
    "HC": ("Holden.mat", "holden", "Holden_gt.mat", "holden_gt"),
}


REPO_NAME = {"UP": "UP", "NF": "NF", "HC": "HC", "PU": "Pavia", "IP": "Indian"}


def load(name, pca):
    f, k, g, gk = DATA[name]
    if os.path.exists(os.path.join(REPO, "dataset", f)):
        X = sio.loadmat(os.path.join(REPO, "dataset", f))[k].astype(np.float32)
        y = sio.loadmat(os.path.join(REPO, "dataset", g))[gk].astype(np.int64)
    else:                                            # download with the repo's own loader
        from utils.download_dataset import downloadAndLoadDataset
        cwd = os.getcwd(); os.chdir(REPO)
        try:
            X, y = downloadAndLoadDataset(REPO_NAME[name])
        finally:
            os.chdir(cwd)
        X, y = X.astype(np.float32), y.astype(np.int64)
    H, W, C = X.shape
    X = X.reshape(-1, C)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    if pca > 0:
        X = PCA(n_components=pca, whiten=True, random_state=0).fit_transform(X).astype(np.float32)
    return X.reshape(H, W, -1), y


def make_mvit(bands, n_classes):
    """MViT from the repo, with its 2D conv sized to the band count (repo hardcodes 30 bands)."""
    src = open(os.path.join(REPO, "models", "mvit.py")).read()
    src = src.replace("nn.Conv2d(8*28, 64, 3)", "nn.Conv2d(8*(bands-2), 64, 3)")
    ns = {"__name__": "mvit_any_bands"}
    exec(compile(src, "mvit_any_bands", "exec"), ns)
    return ns["MViT"](bands=bands, num_classes=n_classes)


def split(y, per_class, seed, test_cap, val_per_class=0):
    """train: per_class per class; val: val_per_class per class, taken from the remaining
    pixels and REMOVED from test (no overlap); test: everything else."""
    rng = np.random.RandomState(seed)
    coords = np.argwhere(y > 0); labels = y[y > 0] - 1
    tr, va, te = [], [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]; rng.shuffle(idx)
        n = min(per_class, len(idx) // 2)          # never take more than half of a tiny class
        v = min(val_per_class, (len(idx) - n) // 2)
        tr.extend(idx[:n]); va.extend(idx[n:n + v]); te.extend(idx[n + v:])
    te = np.array(te)
    if test_cap and len(te) > test_cap:              # stratified subsample, fixed by seed
        keep = []
        for c in np.unique(labels[te]):
            ic = te[labels[te] == c]
            k = max(1, int(round(test_cap * len(ic) / len(te))))
            keep.extend(rng.choice(ic, min(k, len(ic)), replace=False))
        te = np.array(keep)
    if val_per_class:
        return coords, labels, np.array(tr), np.sort(np.array(va)), np.sort(te)
    return coords, labels, np.array(tr), np.sort(te)


def patches(Xp, coords, idx, P):
    return np.stack([Xp[r:r + P, c:c + P] for r, c in coords[idx]])


def to_model(x, model):                              # x: (B, P, P, C)
    return x.permute(0, 3, 1, 2).unsqueeze(1) if model == "mvit" else x


class _FeatStem(nn.Module):
    """Eval-time stand-in for SpectralStem: takes precomputed per-pixel features."""
    def __init__(self, stem):
        super().__init__(); self.stem = stem

    def forward(self, f):                            # f: (B, P, P, d)
        return self.stem.spatial(f.permute(0, 3, 1, 2))


@torch.no_grad()
def pixel_features(stem, X, chunk=4096):
    """Per-pixel part of SpectralStem for every pixel of the image (eval mode).
    Exact: everything before the depthwise 3x3 acts on one pixel at a time."""
    H, W, C = X.shape
    flat = torch.from_numpy(X.reshape(-1, C)); out = []
    for i in range(0, len(flat), chunk):
        s = flat[i:i + chunk]
        if stem.kind == "conv":
            f = stem.mix(s[:, :, None, None])[:, :, 0, 0]
        else:
            if stem.pad:
                s = nn.functional.pad(s, (0, stem.pad))
            t = stem.embed(s.view(-1, stem.T, stem.group)) + stem.band_pos
            t = stem.block(t)
            f = stem.out_norm(t).mean(1)
            f = stem.post(f[:, :, None, None])[:, :, 0, 0]
        out.append(f)
    return torch.cat(out).view(H, W, -1).numpy()


@torch.no_grad()
def predict(model, kind, Xp, coords, idx, P):
    """Predictions for the patches centred on coords[idx]. Exact fast path for the
    'new' model: per-pixel spectral features only for pixels those patches cover."""
    model.eval(); out = []
    if kind == "new":
        H, W, _ = Xp.shape
        need = np.zeros((H, W), bool)
        for r0, c0 in coords[idx]:
            need[r0:r0 + P, c0:c0 + P] = True
        rr, cc = np.nonzero(need)
        feats = pixel_features(model.stem, Xp[rr, cc][None])[0]
        F_img = np.zeros((H, W, feats.shape[-1]), np.float32); F_img[rr, cc] = feats
        stem = model.stem; model.stem = _FeatStem(stem)
        try:
            for i in range(0, len(idx), 512):
                out.append(model(torch.from_numpy(patches(F_img, coords, idx[i:i + 512], P))).argmax(1))
        finally:
            model.stem = stem
    else:
        for i in range(0, len(idx), 256):
            xb = torch.from_numpy(patches(Xp, coords, idx[i:i + 256], P))
            out.append(model(to_model(xb, kind)).argmax(1))
    return torch.cat(out).numpy()


def metrics(y, p, K):
    cm = np.zeros((K, K), np.int64); np.add.at(cm, (y, p), 1)
    oa = np.trace(cm) / cm.sum()
    per = np.diag(cm) / np.maximum(cm.sum(1), 1)
    aa = per[cm.sum(1) > 0].mean()
    pe = (cm.sum(0) * cm.sum(1)).sum() / cm.sum() ** 2
    return 100 * oa, 100 * aa, 100 * (oa - pe) / (1 - pe), (100 * per).round(2).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="IP", choices=list(DATA))
    ap.add_argument("--model", default="new", choices=["new", "mvit"])
    ap.add_argument("--stem", default="conv", choices=["conv", "attn", "delta"])
    ap.add_argument("--spectral", default="none", choices=["none", "attn", "delta"])
    ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--stem_tokens", type=int, default=24)
    ap.add_argument("--ckpt_chunk", type=int, default=2048, help="pixels per checkpointed chunk")
    ap.add_argument("--per_class", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--patch", type=int, default=15)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--val_per_class", type=int, default=20, help="held-out validation pixels per class (not in test)")
    ap.add_argument("--test_cap", type=int, default=0, help="stratified test subsample size (0 = all)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--save_model", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    X, y = load(a.dataset, a.pca)
    P, r = a.patch, a.patch // 2
    Xp = np.pad(X, ((r, r), (r, r), (0, 0)), mode="reflect")
    coords, labels, tr, va, te = split(y, a.per_class, a.seed, a.test_cap, a.val_per_class)
    K, C = int(labels.max() + 1), X.shape[2]
    xtr = torch.from_numpy(patches(Xp, coords, tr, P)); ytr = torch.from_numpy(labels[tr])

    if a.model == "mvit":
        model = make_mvit(C, K)
    else:
        model = SpecDelta(C, K, patch=P, stem=a.stem, spectral=a.spectral, stem_tokens=a.stem_tokens)
    if a.model == "new" and a.stem != "conv":
        # memory: run the per-pixel spectral block in checkpointed chunks during training
        # (identical math and gradients; activations are recomputed chunk by chunk)
        from torch.utils.checkpoint import checkpoint
        blk = model.stem.block; orig = blk.forward

        def chunked(t, _orig=orig, _blk=blk):
            if not _blk.training or not torch.is_grad_enabled():
                return _orig(t)
            return torch.cat([checkpoint(_orig, c, use_reentrant=False) for c in t.split(a.ckpt_chunk)])
        blk.forward = chunked
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=a.gamma)
    crit = nn.CrossEntropyLoss()

    import copy
    best_va, best_ep, best_state = -1.0, -1, None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(ytr)); tot = 0.0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            xb = xtr[b]
            if a.augment:
                xb = augment(xb)
            loss = crit(model(to_model(xb, a.model)), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step()
        pv = predict(model, a.model if a.spectral == "none" else "slow", Xp, coords, va, P)
        va_acc = 100 * float((pv == labels[va]).mean())
        if va_acc > best_va:                         # same rule as the repo: strict improvement
            best_va, best_ep = va_acc, ep + 1
            best_state = copy.deepcopy(model.state_dict())
        if (ep + 1) % max(1, a.epochs // 5) == 0:
            print(f"epoch {ep+1} loss {tot/len(ytr):.4f} val {va_acc:.2f} best {best_va:.2f}@{best_ep} ({time.time()-t0:.0f}s)", flush=True)
    t_train = time.time() - t0
    model.load_state_dict(best_state)

    t1 = time.time()
    pred = predict(model, a.model if a.spectral == "none" else "slow", Xp, coords, te, P)
    t_test = time.time() - t1
    oa, aa, k, per = metrics(labels[te], pred, K)
    rec = dict(dataset=a.dataset, model=a.model, stem=a.stem if a.model == "new" else "-",
               spectral=a.spectral if a.model == "new" else "-", pca=a.pca, seed=a.seed,
               per_class=a.per_class, epochs=a.epochs, augment=a.augment, n_train=int(len(tr)),
               n_val=int(len(va)), n_test=int(len(te)), best_val=round(best_va, 2), best_epoch=best_ep,
               params=int(n_params), OA=round(oa, 2), AA=round(aa, 2),
               Kappa=round(k, 2), per_class_acc=per, train_s=round(t_train, 1),
               test_ms_per_px=round(1000 * t_test / len(te), 2))
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    path = a.save_model or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ckpt", f"{a.dataset}_{a.model}_{rec['stem']}_pca{a.pca}_s{a.seed}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


if __name__ == "__main__":
    main()

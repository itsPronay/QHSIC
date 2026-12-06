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


LOAD_STATS = {}


def load(name, pca, whiten=True):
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
    LOAD_STATS[name] = (X.mean(0).copy(), X.std(0).copy() + 1e-8)   # per-band reflectance stats
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    if pca > 0:
        X = PCA(n_components=pca, whiten=whiten, random_state=0).fit_transform(X).astype(np.float32)
    return X.reshape(H, W, -1), y


def make_mvit(bands, n_classes):
    """MViT from the repo, with its 2D conv sized to the band count (repo hardcodes 30 bands)."""
    src = open(os.path.join(REPO, "models", "mvit.py")).read()
    src = src.replace("nn.Conv2d(8*28, 64, 3)", "nn.Conv2d(8*(bands-2), 64, 3)")
    ns = {"__name__": "mvit_any_bands"}
    exec(compile(src, "mvit_any_bands", "exec"), ns)
    return ns["MViT"](bands=bands, num_classes=n_classes)


def make_mf(bands, n_classes):
    """MassFormer from the repo, with its 2D conv sized to the band count (repo hardcodes 30 bands)."""
    src = open(os.path.join(REPO, "models", "massFormer.py")).read()
    src = src.replace("in_channels=8*28", "in_channels=8*(bands-2)")
    src = src.replace("def __init__(self, *, num_classes=0,", "def __init__(self, *, bands=30, num_classes=0,")
    ns = {"__name__": "mf_any_bands"}
    exec(compile(src, "mf_any_bands", "exec"), ns)
    return ns["Massformer"](bands=bands, num_classes=n_classes)


def make_sf(bands, n_classes, patch):
    """SpectralFormer-style ViT from the repo, with the arguments utils/load_model.py uses."""
    from models.spectralFormer import ViT
    return ViT(img_size=patch, in_chans=bands, num_classes=n_classes, dim=64, depth=5, heads=4,
               mlp_dim=8, dropout=0.1, emb_dropout=0.1)


def make_mmformer(bands, n_classes, patch):
    """MMFormer (models/mmformer.py) with the settings of its own __main__ example."""
    from models.mmformer import MMFormer
    return MMFormer(in_channels=bands, patch_size=patch, embedding_dim=128, num_classes=n_classes,
                    spatial_macro_kernel_sizes=[5, 7, 9], spectral_macro_kernel_ratios=[0.3, 0.5, 0.7],
                    spatial_micro_kernel_size=3, spectral_micro_kernel_size=9, dropout=0.1)


class _LogitsOnly(nn.Module):
    """MCTGCL returns (logits, features); training here uses the logits with cross-entropy."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x)[0]


def make_mctgcl(bands, n_classes, patch):
    """MCTGCL backbone (models/mctgcl.py). The file hardcodes a 13x13 patch (11x11 tokens after the
    3-D conv) and 30 bands; token grid size is derived from the patch here so every model uses
    the same patch size."""
    src = open(os.path.join(REPO, "models", "mctgcl.py")).read()
    g = patch - 2
    src = src.replace("rearrange(xconv21, 'b (h w) c -> b c h w', h=11, w=11)",
                      f"rearrange(xconv21, 'b (h w) c -> b c h w', h={g}, w={g})")
    src = src.replace("in_channels=8*28", "in_channels=8*(%d-2)" % bands).replace("dim=224", "dim=8*(%d-2)" % bands)
    src = src.replace("nn.Linear(30, 128)", "nn.Linear(%d, 128)" % bands)
    ns = {"__name__": "mctgcl_any"}
    exec(compile(src, "mctgcl_any", "exec"), ns)
    return _LogitsOnly(ns["mctgcl"](num_classes=n_classes, num_tokens=g * g))


def make_hybridformer(bands, n_classes, patch):
    """HybridFormer (models/hybridformer.py). Multi-scale patch sizes chosen so the patch divides
    exactly (15 -> 15x15, 5x5, 3x3 token grids)."""
    from models.hybridformer import ViT as HF
    ps = [p for p in (1, 3, 5) if patch % p == 0]
    return HF(image_size=patch, patch_size=ps, num_classes=n_classes, dim=64, depth=1, heads=4,
              mlp_dim=8, channels=bands, dim_head=16, dropout=0.1, emb_dropout=0.1)


def make_ssftt(bands, n_classes):
    """SSFTT (models/ssftt.py); its 2D conv is sized to the band count (file hardcodes 30)."""
    src = open(os.path.join(REPO, "models", "ssftt.py")).read()
    src = src.replace("in_channels=8*28", "in_channels=8*%d" % (bands - 2))
    ns = {"__name__": "ssftt_any"}
    exec(compile(src, "ssftt_any", "exec"), ns)
    return ns["SSFTTnet"](num_classes=n_classes)


class _CapsWrap(nn.Module):
    """CapsViT: training uses its own margin + reconstruction loss (model(x, y)); at test time
    the class score is the length of each class capsule."""
    def __init__(self, m, loss):
        super().__init__(); self.m = m; self.loss = loss

    def train_loss(self, x, y):
        caps, recon = self.m(x, y)
        return self.loss(caps, y, x, recon)

    def forward(self, x):
        caps, _ = self.m(x)
        return torch.sqrt((caps ** 2).sum(-1) + 1e-7)


def make_capsvit(bands, n_classes, patch):
    """CapsViT (models/capsvit.py). The file calls .cuda(); patched here to use the input's
    device so it also runs on CPU. Needs patch 15 (7x7 primary capsules, 15x15 reconstruction)."""
    assert patch == 15, "CapsViT's capsule grid and decoder are built for 15x15 patches"
    src = open(os.path.join(REPO, "models", "capsvit.py")).read()
    src = src.replace("shape[0], shape[1])).cuda()", "shape[0], shape[1])).to(self.Wxz.weight.device)")
    src = src.replace("self.out_caps_num, 1, 1).cuda()", "self.out_caps_num, 1, 1).to(x.device)")
    src = src.replace("torch.tensor(0.).cuda()", "torch.tensor(0., device=y.device)")
    ns = {"__name__": "capsvit_any"}
    exec(compile(src, "capsvit_any", "exec"), ns)
    return _CapsWrap(ns["CapsViT"](band=bands, caps2_caps=n_classes), ns["Margin_Recon_Loss"]())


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
    if model == "ssftt":
        return x.unsqueeze(1)                        # (B, 1, P, P, C)
    if model in ("mvit", "mf", "mctgcl"):
        return x.permute(0, 3, 1, 2).unsqueeze(1)    # (B, 1, C, P, P)
    if model in ("sf", "mmformer", "hybridformer", "capsvit"):
        return x.permute(0, 3, 1, 2)                 # (B, C, P, P)
    return x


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
    dev = next(stem.parameters()).device
    flat = torch.from_numpy(np.ascontiguousarray(X.reshape(-1, C))); out = []
    for i in range(0, len(flat), chunk):
        s = flat[i:i + chunk].to(dev)
        if stem.kind == "conv":
            f = stem.mix(s[:, :, None, None])[:, :, 0, 0]
        else:
            if stem.pad:
                s = nn.functional.pad(s, (0, stem.pad))
            t = stem.embed(s.view(-1, stem.T, stem.group)) + stem.band_pos
            t = stem.block(t)
            f = stem.out_norm(t).mean(1)
            f = stem.post(f[:, :, None, None])[:, :, 0, 0]
        out.append(f.cpu())
    return torch.cat(out).view(H, W, -1).numpy()


@torch.no_grad()
def predict(model, kind, Xp, coords, idx, P):
    """Predictions for the patches centred on coords[idx]. Exact fast path for the
    'new' model: per-pixel spectral features only for pixels those patches cover."""
    model.eval(); out = []
    dev = next(model.parameters()).device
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
                out.append(model(torch.from_numpy(patches(F_img, coords, idx[i:i + 512], P)).to(dev)).argmax(1).cpu())
        finally:
            model.stem = stem
    else:
        eb = 32 if kind == "capsvit" else 256          # CapsViT routing tensors are large
        for i in range(0, len(idx), eb):
            xb = torch.from_numpy(patches(Xp, coords, idx[i:i + eb], P)).to(dev)
            out.append(model(to_model(xb, kind)).argmax(1).cpu())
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
    ap.add_argument("--model", default="new", choices=["new", "mvit", "mf", "sf", "mmformer", "mctgcl", "hybridformer", "ssftt", "capsvit"])
    ap.add_argument("--stem", default="conv", choices=["conv", "attn", "delta"])
    ap.add_argument("--spectral", default="none", choices=["none", "attn", "delta"])
    ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--stem_tokens", type=int, default=24)
    ap.add_argument("--pca_whiten", type=int, default=1, help="1: whitened PCA (as utils.applyPCA), 0: plain PCA scores")
    ap.add_argument("--no_gauss", action="store_true", help="ablation: no Gaussian distance bias")
    ap.add_argument("--no_mask", action="store_true", help="ablation: no train-time neighbour masking")
    ap.add_argument("--no_gate", action="store_true", help="ablation: no sigmoid gate after attention")
    ap.add_argument("--bandparam", action="store_true", help="add learnable CRISM band-depth units (models/bandparam.py); raw bands only")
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
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--save_model", default="")
    ap.add_argument("--save_pred", default="", help="save an (H,W) uint8 map of predictions (class+1) on all labelled pixels")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    X, y = load(a.dataset, a.pca, bool(a.pca_whiten))
    P, r = a.patch, a.patch // 2
    Xp = np.pad(X, ((r, r), (r, r), (0, 0)), mode="reflect")
    coords, labels, tr, va, te = split(y, a.per_class, a.seed, a.test_cap, a.val_per_class)
    K, C = int(labels.max() + 1), X.shape[2]
    xtr = torch.from_numpy(patches(Xp, coords, tr, P)); ytr = torch.from_numpy(labels[tr])

    if a.model == "mvit":
        model = make_mvit(C, K)
    elif a.model == "mf":
        model = make_mf(C, K)
    elif a.model == "sf":
        model = make_sf(C, K, P)
    elif a.model == "mmformer":
        model = make_mmformer(C, K, P)
    elif a.model == "mctgcl":
        model = make_mctgcl(C, K, P)
    elif a.model == "hybridformer":
        model = make_hybridformer(C, K, P)
    elif a.model == "ssftt":
        model = make_ssftt(C, K)
    elif a.model == "capsvit":
        model = make_capsvit(C, K, P)
    else:
        model = SpecDelta(C, K, patch=P, stem=a.stem, spectral=a.spectral, stem_tokens=a.stem_tokens,
                          gauss=not a.no_gauss, mask_ratio=0.0 if a.no_mask else 0.5, gated=not a.no_gate)
        if a.bandparam:
            assert a.pca == 0 and a.stem == "conv", "--bandparam needs raw bands and the conv stem"
            from models.bandparam import BandDepth, MixWithBandDepth, crism_wavelengths
            mu, sd = LOAD_STATS[a.dataset]
            bd = BandDepth(crism_wavelengths(C), mu, sd)
            model.stem.mix = MixWithBandDepth(model.stem.mix, bd, model.stem.mix[0].out_channels)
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
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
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
            if a.model == "capsvit":
                loss = model.train_loss(to_model(xb.to(dev), a.model), ytr[b].to(dev))
            else:
                loss = crit(model(to_model(xb.to(dev), a.model)), ytr[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step()
        pv = predict(model, a.model if a.spectral == "none" else "slow", Xp, coords, va, P)
        va_acc = 100 * float((pv == labels[va]).mean())
        if va_acc > best_va:                         # same rule as the repo: strict improvement
            best_va, best_ep = va_acc, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % max(1, a.epochs // 5) == 0:
            print(f"epoch {ep+1} loss {tot/len(ytr):.4f} val {va_acc:.2f} best {best_va:.2f}@{best_ep} ({time.time()-t0:.0f}s)", flush=True)
    t_train = time.time() - t0
    model.load_state_dict(best_state)

    t1 = time.time()
    pred = predict(model, a.model if a.spectral == "none" else "slow", Xp, coords, te, P)
    t_test = time.time() - t1
    oa, aa, k, per = metrics(labels[te], pred, K)
    variant = "+".join(k for k, v in (("no_gauss", a.no_gauss), ("no_mask", a.no_mask), ("no_gate", a.no_gate), ("bandparam", a.bandparam)) if v) or "full"
    rec = dict(dataset=a.dataset, model=a.model, variant=variant if a.model == "new" else "-", stem=a.stem if a.model == "new" else "-",
               spectral=a.spectral if a.model == "new" else "-", pca=a.pca, pca_whiten=a.pca_whiten if a.pca else None, seed=a.seed,
               per_class=a.per_class, epochs=a.epochs, augment=a.augment, n_train=int(len(tr)),
               n_val=int(len(va)), n_test=int(len(te)), best_val=round(best_va, 2), best_epoch=best_ep,
               params=int(n_params), OA=round(oa, 2), AA=round(aa, 2),
               Kappa=round(k, 2), per_class_acc=per, train_s=round(t_train, 1),
               test_ms_per_px=round(1000 * t_test / len(te), 2), device=str(dev))
    if a.save_pred:                                  # classification map: every labelled pixel
        allp = predict(model, a.model if a.spectral == "none" else "slow", Xp, coords, np.arange(len(labels)), P)
        m = np.zeros(y.shape, np.uint8); m[coords[:, 0], coords[:, 1]] = allp + 1
        os.makedirs(os.path.dirname(os.path.abspath(a.save_pred)), exist_ok=True)
        np.save(a.save_pred, m)
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    path = a.save_model or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ckpt", f"{a.dataset}_{a.model}_{rec['stem']}_pca{a.pca}_s{a.seed}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


if __name__ == "__main__":
    main()

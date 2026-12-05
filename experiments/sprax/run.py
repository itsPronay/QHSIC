"""
EPNet on HyMars (CRISM) datasets, small-sample protocol of MMFormer (TGRS 2026):
10 labeled pixels per class for training, all remaining labeled pixels for test, PCA-30, 13x13 patches.

python run.py --dataset HC --variants full,full_muon,no_engram,no_parallax --seed 42
Writes results/<dataset>_<variant>_s<seed>.json
"""
import argparse, json, math, os, time
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, cohen_kappa_score

from model import EPNet

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"HC": ("Holden", "holden"), "NF": ("NiliFossae", "NiliFossae"), "UP": ("Utopia", "Utopia")}
VARIANTS = {
    "full":        dict(use_engram=True,  use_parallax=True,  muon=False),
    "full_muon":   dict(use_engram=True,  use_parallax=True,  muon=True),
    "no_engram":   dict(use_engram=False, use_parallax=True,  muon=False),
    "no_parallax": dict(use_engram=True,  use_parallax=False, muon=False),
    "base":        dict(use_engram=False, use_parallax=False, muon=False),
}


class LazyPatches:
    """Cuts P x P patches from a padded cube on demand (used when PCA is off: full-band patches are too big)."""
    def __init__(self, pad, pos, P):
        self.pad, self.pos, self.P = pad, pos, P

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, sl):
        P = self.P
        return np.stack([self.pad[i:i + P, j:j + P] for i, j in self.pos[sl]])


def load(name, seed, P, train_per_class=10, n_pca=30):
    f, key = FILES[name]
    raw = sio.loadmat(os.path.join(HERE, "data", f + ".mat"))[key].astype(np.float32)
    gt = sio.loadmat(os.path.join(HERE, "data", f + "_gt.mat"))[key + "_gt"].astype(int)
    H, W, L = raw.shape
    flat = StandardScaler().fit_transform(raw.reshape(-1, L)).astype(np.float32)
    del raw
    spec = flat.reshape(H, W, L)
    if n_pca > 0:
        cube = PCA(n_pca, whiten=True, random_state=0).fit_transform(flat).astype(np.float32).reshape(H, W, n_pca)
    else:
        cube = spec                                     # no PCA: all z-scored bands go to the spatial branch
    # 3x3 center-region mean spectrum (noise reduction for CRISM)
    sp = np.pad(spec, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    spec3 = sum(sp[i:i + H, j:j + W] for i in range(3) for j in range(3)) / 9.0
    del sp
    rs = np.random.RandomState(seed)
    tr = np.zeros_like(gt, bool)
    for c in range(1, gt.max() + 1):
        idx = np.argwhere(gt == c); rs.shuffle(idx)
        tr[tuple(idx[:train_per_class].T)] = True
    te = (gt > 0) & ~tr
    r = P // 2
    pad = np.pad(cube, ((r, r), (r, r), (0, 0)), mode="reflect")
    del cube, flat, spec
    gpad = np.pad(gt, 2)

    def take(mask, lazy=False):
        pos = np.argwhere(mask)
        X = LazyPatches(pad, pos, P) if lazy else np.stack([pad[i:i + P, j:j + P] for i, j in pos])
        S = spec3[mask].astype(np.float32)
        y = gt[mask] - 1
        bnd = np.array([(((w := gpad[i:i + 5, j:j + 5]) > 0) & (w != gt[i, j])).any() for i, j in pos])
        return X, S, y, bnd

    return take(tr), take(te, lazy=(n_pca == 0)), int(gt.max()), L, pad.shape[-1]


def augment(x):
    if torch.rand(1) < 0.5: x = x.flip(1)
    if torch.rand(1) < 0.5: x = x.flip(2)
    return torch.rot90(x, int(torch.randint(4, (1,))), (1, 2))


def make_opt(model, muon, lr, epochs, steps):
    if muon:
        mat = [p for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "pos" not in n]
        ids = {id(p) for p in mat}
        rest = [p for p in model.parameters() if id(p) not in ids]
        opts = [torch.optim.Muon(mat, lr=0.02, weight_decay=0.05, adjust_lr_fn="match_rms_adamw"),
                torch.optim.AdamW(rest, lr=lr, weight_decay=0.05)]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)]
    scheds = [torch.optim.lr_scheduler.OneCycleLR(o, o.param_groups[0]["lr"], total_steps=epochs * steps,
                                                  pct_start=0.1) for o in opts]
    return opts, scheds


@torch.no_grad()
def predict(model, X, S, bs=256):
    model.eval()
    preds, corr, gate = [], [], []
    for i in range(0, len(X), bs):
        o = model(torch.from_numpy(X[i:i + bs]), torch.from_numpy(S[i:i + bs]))
        preds.append(o.argmax(1).numpy())
        last = model.spa.blocks[-1].attn.last_corr
        if last is not None:
            corr.append(last[:, model.spa.center].numpy())
        if model.spe.engram is not None:
            gate.append(model.spe.engram.last_gate.mean((1, 2)).numpy())
    return (np.concatenate(preds), np.concatenate(corr) if corr else None,
            np.concatenate(gate) if gate else None)


def run_variant(name, v, data, args):
    (Xtr, Str, ytr, _), (Xte, Ste, yte, bnd), ncls, L, C = data
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    cfg = VARIANTS[v]
    model = EPNet(L, C, ncls, P=args.patch, use_engram=cfg["use_engram"], use_parallax=cfg["use_parallax"])
    steps = math.ceil(len(Xtr) / args.bs)
    opts, scheds = make_opt(model, cfg["muon"], args.lr, args.epochs, steps)
    Xt, St, yt = torch.from_numpy(Xtr), torch.from_numpy(Str), torch.from_numpy(ytr).long()
    t0 = time.time(); losses = []
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(len(Xt)); el = []
        for i in range(0, len(Xt), args.bs):
            idx = perm[i:i + args.bs]
            out, a_spa, a_spe = model(augment(Xt[idx]), St[idx], aux=True)
            loss = F.cross_entropy(out, yt[idx]) + 0.3 * (F.cross_entropy(a_spa, yt[idx]) +
                                                          F.cross_entropy(a_spe, yt[idx]))
            for o in opts: o.zero_grad()
            loss.backward()
            for o in opts: o.step()
            for s in scheds: s.step()
            el.append(loss.item())
        losses.append(float(np.mean(el)))
    ttrain = time.time() - t0
    t0 = time.time()
    pred, corr, gate = predict(model, Xte, Ste)
    tinf = time.time() - t0
    cm = confusion_matrix(yte, pred, labels=list(range(ncls)))
    per_class = (np.diag(cm) / np.maximum(cm.sum(1), 1)).tolist()
    res = dict(dataset=name, variant=v, seed=args.seed, epochs=args.epochs, pca=args.pca,
               oa=float((pred == yte).mean()), aa=float(np.mean(per_class)),
               kappa=float(cohen_kappa_score(yte, pred)), per_class=per_class,
               oa_boundary=float((pred[bnd] == yte[bnd]).mean()) if bnd.any() else None,
               oa_interior=float((pred[~bnd] == yte[~bnd]).mean()),
               frac_boundary=float(bnd.mean()), n_train=len(ytr), n_test=len(yte),
               params=sum(p.numel() for p in model.parameters()),
               train_time=ttrain, infer_time=tinf, loss=losses)
    if corr is not None:
        res["parallax_corr_boundary"] = float(corr[bnd].mean()) if bnd.any() else None
        res["parallax_corr_interior"] = float(corr[~bnd].mean())
        res["parallax_r_gain"] = [b.attn.r_gain.detach().abs().mean().item() for b in model.spa.blocks]
    if gate is not None:
        res["engram_gate_mean"] = float(gate.mean())
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", f"{name}_{v}{'' if args.pca == 30 else f'_pca{args.pca}'}_s{args.seed}.json"), "w"))
    print(f"{name} {v:12s} pca={args.pca} OA={res['oa']*100:.2f} AA={res['aa']*100:.2f} K={res['kappa']*100:.2f} "
          f"bnd={(res['oa_boundary'] or 0)*100:.2f} int={res['oa_interior']*100:.2f} "
          f"train={ttrain:.0f}s infer={tinf:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HC")
    ap.add_argument("--variants", default="full,no_engram,no_parallax,base")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patch", type=int, default=13)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pca", type=int, default=30, help="PCA components for the spatial branch; 0 = no PCA")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    data = load(args.dataset, args.seed, args.patch, n_pca=args.pca)
    print(f"{args.dataset}: train={len(data[0][2])} test={len(data[1][2])} bands={data[3]} "
          f"classes={data[2]} spatial_ch={data[4]} load={time.time()-t0:.0f}s", flush=True)
    for v in args.variants.split(","):
        run_variant(args.dataset, v, data, args)


if __name__ == "__main__":
    main()

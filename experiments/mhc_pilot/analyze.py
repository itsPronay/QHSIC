import json, glob, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", "*.json")))]
groups = collections.defaultdict(list)
for r in R:
    groups[(r["split"], r["depth"], r["mode"])].append(r)


def ms(v):
    v = np.array(v, float)
    return f"{100*v.mean():5.2f}±{100*v.std():4.2f}" if len(v) > 1 else f"{100*v.mean():5.2f}     "


for split in ["few10", "disjoint"]:
    print(f"\n=== {split}: test accuracy (mean±std over seeds) ===")
    print(f"{'depth':>5} {'mode':>4} {'n':>2} {'OA':>12} {'AA':>12} {'Kappa':>12} {'OA_bnd':>12} {'OA_int':>12} "
          f"{'gmax':>7} {'gain_f':>7} {'gain_b':>7}")
    for d in [4, 8, 16, 32]:
        for m in ["res", "hc", "mhc"]:
            g = groups.get((split, d, m))
            if not g:
                continue
            gm = np.mean([max(r["hist"]["gnorm_max"]) for r in g])
            gf = np.mean([r.get("gain_fwd", 1) for r in g]); gb = np.mean([r.get("gain_bwd", 1) for r in g])
            print(f"{d:>5} {m:>4} {len(g):>2} {ms([r['oa'] for r in g]):>12} {ms([r['aa'] for r in g]):>12} "
                  f"{ms([r['kappa'] for r in g]):>12} {ms([r['oa_boundary'] for r in g]):>12} "
                  f"{ms([r['oa_interior'] for r in g]):>12} {gm:7.2f} {gf:7.2f} {gb:7.2f}")

    print(f"\n=== {split}: layer-wise diagnostics (mean over seeds) — probe acc / R2 own spectrum / "
          f"R2 pixel detail (own - patch mean) ===")
    for d in [8, 16, 32]:
        for m in ["res", "hc", "mhc"]:
            g = groups.get((split, d, m))
            if not g:
                continue
            L = len(g[0]["layers"])
            pick = sorted(set([0, 1, L // 4, L // 2, 3 * L // 4, L - 1]))
            row = []
            for l in pick:
                p = np.mean([r["layers"][l]["probe_acc"] for r in g])
                o = np.mean([r["layers"][l]["r2_own"] for r in g])
                dt = np.mean([r["layers"][l]["r2_detail"] for r in g])
                row.append(f"L{l}:{p:.2f}/{o:.2f}/{dt:.2f}")
            print(f"d={d:<2} {m:>4}  " + "  ".join(row))

"""
Build every LaTeX table and number used in the papers from the results files, so the
text never carries a hand-copied value.

Setting: Mars CRISM (UP/NF/HC), RAW bands (no PCA), 20 train + 20 val pixels per class,
val disjoint from test, best-val checkpoint, 100 epochs, seeds 0-2.

Inputs : results/mars_results.jsonl (MarsLite + MViT raw runs), results/raw_results.jsonl
         (ablations), results/kaggle_raw.jsonl (other baselines), results/flops_all_pca0.json,
         results/dataset_stats.json
Outputs: ../paper/common/tables/*.tex and ../paper/common/numbers.tex
"""
import json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper", "common")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)

rows = []
for f in ("mars_results.jsonl", "raw_results.jsonl", "kaggle_raw.jsonl"):   # later files win
    p = os.path.join(HERE, "results", f)
    if os.path.exists(p):
        rows += [json.loads(l) for l in open(p)]
FL = json.load(open(os.path.join(HERE, "results", "flops_all_pca0.json")))
STATS = json.load(open(os.path.join(HERE, "results", "dataset_stats.json")))
DS = ["UP", "NF", "HC"]
N = {}
def put(name, val, f="{:.2f}"):
    N[name] = f.format(val) if isinstance(val, (float, int, np.floating, np.integer)) else str(val)
NAME = {"ssftt": "SSFTT", "sf": "SpectralFormer", "mvit": "MViT", "mf": "MASSFormer", "capsvit": "CapsViT",
        "hybridformer": "HybridFormer", "mctgcl": "MCTGCL", "mmformer": "MMFormer", "ours": r"\ours{}"}
TAG = {"ssftt": "Ssftt", "sf": "Sf", "mvit": "Mvit", "mf": "Mf", "capsvit": "Capsvit", "hybridformer": "Hybrid",
       "mctgcl": "Mctgcl", "mmformer": "Mmformer", "ours": "Ours"}
# Final MarsLite = no neighbour masking. Ablations are relative to it; the masked model is "+mask".
FINAL_MAP = {"no_mask": "ours", "full": "ours[+mask]", "no_gauss+no_mask": "ours[no_gauss]", "no_mask+no_gate": "ours[no_gate]"}
METHODS = ["ssftt", "sf", "mvit", "mf", "capsvit", "hybridformer", "mctgcl", "mmformer", "ours"]

runs = {}
for r in rows:
    if r.get("pca", 0) != 0 or r["epochs"] != 100 or r.get("per_class", 20) != 20:
        continue
    m = r["model"]
    if m == "new":
        if r.get("stem") != "conv" or r.get("spectral", "none") not in ("none", None):
            continue
        v = r.get("variant") or "full"
        m = FINAL_MAP.get(v)
        if m is None:
            continue
    runs.setdefault((r["dataset"], m), {})[r["seed"]] = r


def stat(d, m, field="OA"):
    v = np.array([x[field] for x in runs.get((d, m), {}).values()], float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)) if len(v) else (np.nan, np.nan, 0)


def fmt(mu, sd, n):
    return f"{mu:.2f}$\\pm${sd:.2f}" if n else "--"


def ranked(cells_vals, fmt_cells):
    means = np.array([v[0] for v in cells_vals])
    order = np.argsort(-np.nan_to_num(means, nan=-1))
    out = []
    for j, c in enumerate(fmt_cells):
        if cells_vals[j][2] and j == order[0]: c = r"\textbf{" + c + "}"
        elif cells_vals[j][2] and j == order[1]: c = r"\underline{" + c + "}"
        out.append(c)
    return out


def write(name, lines):
    open(os.path.join(OUT, "tables", name), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main table (transposed: models as rows)
main = [r"\begin{table*}[!t]", r"\centering",
        r"\caption{Classification results on the three HyMars scenes (\%, mean $\pm$ std over three seeds). "
        r"Every model gets the same raw-band input, 20 training and 20 validation pixels per class "
        r"(validation pixels removed from the test set) and is scored at its best-validation epoch. "
        r"Params and MFLOPs are per $15\times15$ patch on UP (432 bands). Best in bold, second best underlined.}",
        r"\label{tab:main}", r"\setlength{\tabcolsep}{2.6pt}", r"\footnotesize",
        r"\begin{tabular}{lrr" + "ccc" * len(DS) + "}", r"\toprule",
        r" & & & " + " & ".join(r"\multicolumn{3}{c}{" + d + "}" for d in DS) + r" \\",
        "".join(rf"\cmidrule(lr){{{4+3*i}-{6+3*i}}}" for i in range(len(DS))),
        r"Model & Params & MFLOPs & " + " & ".join(["OA", "AA", r"$\kappa$"] * len(DS)) + r" \\", r"\midrule"]
cols = {}
for d in DS:
    for f in ("OA", "AA", "Kappa"):
        vals = [stat(d, m, f) for m in METHODS]
        cols[(d, f)] = ranked(vals, [fmt(*v) for v in vals])
for i, m in enumerate(METHODS):
    if m == "ours":
        main.append(r"\midrule")
    cells = [cols[(d, f)][i] for d in DS for f in ("OA", "AA", "Kappa")]
    main.append(f"{NAME[m]} & {FL[f'params_{m}_pca0']/1e6:.2f}M & {FL[f'UP_{m}_pca0']:.0f} & " + " & ".join(cells) + r" \\")
main += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
write("main.tex", main)

# compact OA-only version (GRSL, single column)
oa = [r"\begin{table}[!t]", r"\centering",
      r"\caption{OA (\%, mean $\pm$ std, three seeds), parameters and MFLOPs per patch (UP, 432 bands). "
      r"Same raw-band input and protocol for every model. Best in bold, second underlined.}",
      r"\label{tab:oa}", r"\setlength{\tabcolsep}{2pt}", r"\scriptsize",
      r"\begin{tabular}{lrrccc}", r"\toprule", r"Model & Params & MFLOPs & UP & NF & HC \\", r"\midrule"]
oacols = {}
for d in DS:
    vals = [stat(d, m) for m in METHODS]
    oacols[d] = ranked(vals, [fmt(*v) for v in vals])
for i, m in enumerate(METHODS):
    if m == "ours":
        oa.append(r"\midrule")
    oa.append(f"{NAME[m]} & {FL[f'params_{m}_pca0']/1e6:.2f}M & {FL[f'UP_{m}_pca0']:.0f} & " +
              " & ".join(oacols[d][i] for d in DS) + r" \\")
oa += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("main_oa.tex", oa)

# ---------------------------------------------------------------- ablation (20 and 5 labels per class)
ABL = [("ours", r"\ours{}"), ("ours[no_gauss]", "w/o Gaussian distance bias"),
       ("ours[no_gate]", "w/o attention output gate"), ("ours[+mask]", r"+ neighbor-token masking~\cite{wang2025mvit}")]
abl5 = {}
for f in ("abl_n5.jsonl", "kaggle_raw.jsonl"):
    p = os.path.join(HERE, "results", f)
    for l in (open(p) if os.path.exists(p) else []):
        r = json.loads(l)
        if r["model"] != "new" or r.get("per_class") != 5 or r.get("pca", 0) != 0:
            continue
        k = FINAL_MAP.get(r.get("variant") or "full")
        if k:
            abl5.setdefault((r["dataset"], k), {})[r["seed"]] = r


def stat5(d, m, field="OA"):
    v = np.array([x[field] for x in abl5.get((d, m), {}).values()], float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)) if len(v) else (np.nan, np.nan, 0)


ab = [r"\begin{table}[!t]", r"\centering",
      r"\caption{Ablation of \ours{}: OA (\%, mean $\pm$ std over three seeds, raw bands) with 20 and with 5 labeled pixels per class, and the mean change in validation accuracy over the nine runs ($\Delta$Val).}",
      r"\label{tab:ablation}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
      r"\begin{tabular}{lcccc}", r"\toprule", r"Variant & UP & NF & HC & $\Delta$Val \\"]
for lab, st, src in (("20 labels per class", stat, runs), ("5 labels per class", stat5, abl5)):
    ab += [r"\midrule", r"\multicolumn{5}{l}{\emph{" + lab + r"}} \\"]
    for k, name in ABL:
        if k == "ours[+mask]" and st is stat5:
            continue
        dv = ""
        if k != "ours":
            diffs = [src[(d, k)][s_]["best_val"] - src[(d, "ours")][s_]["best_val"]
                     for d in DS for s_ in src.get((d, k), {}) if s_ in src.get((d, "ours"), {})]
            dv = f"{np.mean(diffs):+.2f}" if diffs else "--"
            if st is stat5:
                put("valAblFive" + {"ours[no_gauss]": "NoGauss", "ours[no_gate]": "NoGate"}[k], float(np.mean(diffs)) if diffs else 0.0, "{:+.2f}")
                put("worseAblFive" + {"ours[no_gauss]": "NoGauss", "ours[no_gate]": "NoGate"}[k], sum(x < 0 for x in diffs), "{}")
        ab.append(name + " & " + " & ".join(fmt(*st(d, k)) for d in DS) + f" & {dv}" + r" \\")
ab += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("ablation.tex", ab)
for t, k in (("NoGauss", "ours[no_gauss]"), ("NoGate", "ours[no_gate]")):
    for d in DS:
        if stat5(d, k)[2] and stat5(d, "ours")[2]:
            put("ablFive" + t + d, stat5(d, k)[0] - stat5(d, "ours")[0], "{:+.2f}")

# ---------------------------------------------------------------- datasets
dt = [r"\begin{table}[!t]", r"\centering",
      r"\caption{HyMars scenes and the per-seed split (pixels).}", r"\label{tab:data}",
      r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{lcccrrrr}", r"\toprule",
      r"Scene & Size & Bands & Cl. & Labeled & Train & Val & Test \\", r"\midrule"]
for d in DS:
    s = STATS[d]; r0 = runs[(d, "ours")][0]
    dt.append(f"{d} & ${s['shape'][0]}\\times{s['shape'][1]}$ & {s['bands']} & {s['classes']} & {s['labelled']} & "
              f"{r0['n_train']} & {r0['n_val']} & {r0['n_test']}" + r" \\")
dt += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("datasets.tex", dt)

# ---------------------------------------------------------------- per class (all models)
for d in DS:
    K = STATS[d]["classes"]
    pc = [r"\begin{table*}[!t]", r"\centering",
          rf"\caption{{Per-class accuracy on {d} (\%, mean over three seeds; number of labelled pixels in brackets).}}",
          rf"\label{{tab:pc{d}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{l" + "c" * len(METHODS) + "}", r"\toprule",
          "Class & " + " & ".join(NAME[m] for m in METHODS) + r" \\", r"\midrule"]
    per = {m: (np.mean([x["per_class_acc"] for x in runs[(d, m)].values()], 0) if (d, m) in runs else None) for m in METHODS}
    for c in range(K):
        vals = [per[m][c] if per[m] is not None else np.nan for m in METHODS]
        best = np.nanmax(vals) if not all(np.isnan(vals)) else np.nan
        cells = [(r"\textbf{%.2f}" % v if v == best else "%.2f" % v) if not np.isnan(v) else "--" for v in vals]
        pc.append(f"C{c+1} ({STATS[d]['counts'][c]}) & " + " & ".join(cells) + r" \\")
    pc += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write(f"perclass_{d}.tex", pc)


# ---------------------------------------------------------------- per-scene comparison tables (HyMars style)
def _ms(vals):
    v = np.array(vals, float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (np.nan, np.nan)


def _rank_cells(pairs):
    """Bold every value tied for best, underline every value tied for second (at 2 decimals)."""
    r = [round(p[0], 2) if not np.isnan(p[0]) else np.nan for p in pairs]
    vals = sorted({x for x in r if not np.isnan(x)}, reverse=True)
    best = vals[0] if vals else None
    second = vals[1] if len(vals) > 1 else None
    cells = []
    for (mu, sd), x in zip(pairs, r):
        if np.isnan(mu):
            cells.append("--"); continue
        c = f"{mu:.2f}$\\pm${sd:.2f}"
        if x == best: c = r"\textbf{" + c + "}"
        elif x == second: c = r"\underline{" + c + "}"
        cells.append(c)
    return cells


CLASS_NAMES = {   # HyMars class names (Xi et al., TGRS 2025, Tables I-III)
    "HC": ["Analcime", "Plagioclase", "Prehnite", "High-Ca pyroxene", "Serpentine", "Margarite"],
    "NF": ["Fe-olivine", "Epidote", "Chlorite", "Bassanite", "Illite/muscovite", "Mg-carbonate", "Plagioclase", "Prehnite", "Serpentine"],
    "UP": ["Analcime", "Bassanite", "High-Ca pyroxene", "Illite/muscovite", "Low-Ca pyroxene", "Mg-smectite", "Monohydr. sulfate", "Plagioclase", "Prehnite"],
}
SCENE = {"UP": "Utopia Planitia (UP)", "NF": "Nili Fossae (NF)", "HC": "Holden Crater (HC)"}
for d in DS:
    K = STATS[d]["classes"]
    t = [r"\begin{table*}[!t]", r"\centering",
         rf"\caption{{Classification performance (\%) of various methods on the {d} dataset (mean $\pm$ std over three seeds; 20 labeled pixels per class, raw bands). Best in bold, second best underlined.}}",
         rf"\label{{tab:cmp{d}}}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\begin{tabular}{l" + "c" * len(METHODS) + "}", r"\toprule",
         "Class & " + " & ".join(NAME[m] for m in METHODS) + r" \\", r"\midrule"]
    for c in range(K):
        pairs = [_ms([x["per_class_acc"][c] for x in runs.get((d, m), {}).values()]) for m in METHODS]
        t.append(f"{c+1} {CLASS_NAMES[d][c]} & " + " & ".join(_rank_cells(pairs)) + r" \\")
    t.append(r"\midrule")
    for f, lab in (("OA", "OA"), ("AA", "AA"), ("Kappa", "Kappa")):
        pairs = [_ms([x[f] for x in runs.get((d, m), {}).values()]) for m in METHODS]
        t.append(f"{lab} & " + " & ".join(_rank_cells(pairs)) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write(f"cmp_{d}.tex", t)

# model size / cost table
cost = [r"\begin{table}[!t]", r"\centering",
        r"\caption{Model size and cost per $15\times15$ patch on UP (432 bands), and mean OA over the three scenes (\%).}",
        r"\label{tab:cost}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrc}", r"\toprule", r"Model & Params & MFLOPs & Mean OA \\", r"\midrule"]
mo = []
for m in METHODS:
    v = [stat(d, m)[0] for d in DS]
    mo.append((np.mean(v), 0.0) if all(not np.isnan(x) for x in v) else (np.nan, np.nan))
mc = [c.replace("$\\pm$0.00", "") for c in _rank_cells(mo)]
for i, m in enumerate(METHODS):
    if m == "ours": cost.append(r"\midrule")
    cost.append(f"{NAME[m]} & {FL[f'params_{m}_pca0']/1e6:.2f}M & {FL[f'UP_{m}_pca0']:.0f} & {mc[i]}" + r" \\")
cost += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("cost.tex", cost)

# ---------------------------------------------------------------- numbers for the text


for m in METHODS:
    put("params" + TAG[m], FL[f"params_{m}_pca0"] / 1e3, "{:.0f}")
    put("paramsM" + TAG[m], FL[f"params_{m}_pca0"] / 1e6, "{:.2f}")
    put("flops" + TAG[m], FL[f"UP_{m}_pca0"], "{:.0f}")
    oas = []
    for d in DS:
        mu, sd, n = stat(d, m)
        if n:
            put("oa" + TAG[m] + d, mu); put("sd" + TAG[m] + d, sd); oas.append(mu)
    if len(oas) == len(DS):
        put("oa" + TAG[m] + "Mean", float(np.mean(oas)))
# MarsLite vs each baseline, paired by (dataset, seed)
summary = []
for m in METHODS[:-1]:
    dd = []
    for d in DS:
        a, b = runs.get((d, "ours"), {}), runs.get((d, m), {})
        dd += [a[s]["OA"] - b[s]["OA"] for s in sorted(set(a) & set(b))]
    if not dd:
        continue
    dd = np.array(dd); t = TAG[m]
    put("win" + t, int((dd > 0).sum()), "{}"); put("n" + t, len(dd), "{}"); put("gain" + t, dd.mean(), "{:+.2f}")
    if len(dd) >= 6 and np.any(dd != 0):
        put("p" + t, wilcoxon(dd).pvalue, "{:.3f}")
    summary.append((NAME[m], int((dd > 0).sum()), len(dd), dd.mean()))
put("ratioParamsMvit", FL["params_mvit_pca0"] / FL["params_ours_pca0"], "{:.1f}")
for m in ("capsvit", "mmformer", "sf", "hybridformer", "mctgcl"):
    for k, v in (("ratioParams", FL[f"params_{m}_pca0"] / FL["params_ours_pca0"]), ("ratioFlops", FL[f"UP_{m}_pca0"] / FL["UP_ours_pca0"])):
        put(k + TAG[m], v, "{:.1f}" if v < 10 else "{:.0f}")
put("ratioFlopsMvit", FL["UP_mvit_pca0"] / FL["UP_ours_pca0"], "{:.1f}")
for k, _ in ABL[1:]:
    t = {"ours[no_gauss]": "NoGauss", "ours[+mask]": "PlusMask", "ours[no_gate]": "NoGate"}[k]
    for d in DS:
        mu, _, n = stat(d, k)
        if n:
            put("abl" + t + d, mu - stat(d, "ours")[0], "{:+.2f}")
# rank of MarsLite per dataset
for d in DS:
    means = {m: stat(d, m)[0] for m in METHODS if stat(d, m)[2]}
    if "ours" in means:
        put("rankOurs" + d, 1 + sum(v > means["ours"] for v in means.values()), "{}")

# ---------------------------------------------------------------- input preprocessing (TGRS discussion)
pre = {}
for f in ("mars_results.jsonl", "raw_results.jsonl", "new_results.jsonl", "kaggle_raw.jsonl"):
    p = os.path.join(HERE, "results", f)
    for l in (open(p) if os.path.exists(p) else []):
        r = json.loads(l)
        if r["epochs"] != 100 or r.get("per_class", 20) != 20 or r["model"] not in ("new", "mvit"):
            continue
        if r["model"] == "new" and (r.get("stem") != "conv" or (r.get("variant") or "full") != "no_mask"):
            continue
        inp = "raw" if r["pca"] == 0 else ("white" if r.get("pca_whiten", 1) in (1, None) else "plain")
        pre.setdefault((r["dataset"], "ours" if r["model"] == "new" else "mvit", inp), {})[r["seed"]] = r["OA"]
PROBE = json.load(open(os.path.join(HERE, "results", "pca_probe_whitening.json")))
wt = [r"\begin{table}[!t]", r"\centering",
      r"\caption{Effect of the input on OA (\%, mean $\pm$ std over three seeds): whitened PCA-30 (the usual setting), "
      r"plain PCA-30 scores, and all bands. The linear probe is logistic regression on single-pixel spectra.}",
      r"\label{tab:input}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
      r"\begin{tabular}{llccc}", r"\toprule", r"Model & Input & UP & NF & HC \\", r"\midrule"]
for nm, k in (("PCA-30, whitened", "pca30_whitened"), ("PCA-30, plain", "pca30_unwhitened"), ("all bands", "raw")):
    wt.append((r"\multirow{3}{*}{Probe}" if k == "pca30_whitened" else "") + f" & {nm} & " +
              " & ".join(f"{PROBE[d][k][0]:.2f}$\\pm${PROBE[d][k][1]:.2f}" for d in DS) + r" \\")
for m, lab in (("mvit", "MViT"), ("ours", r"\ours{}")):
    wt.append(r"\midrule")
    for inp, nm in (("white", "PCA-30, whitened"), ("plain", "PCA-30, plain"), ("raw", "all bands")):
        cells = []
        for d in DS:
            v = np.array(list(pre.get((d, m, inp), {}).values()), float)
            cells.append(f"{v.mean():.2f}$\\pm${v.std(ddof=1) if len(v) > 1 else 0:.2f}" if len(v) else "--")
            if len(v): put("oa" + TAG[m] + {"white": "White", "plain": "Plain", "raw": "Raw"}[inp] + d, float(v.mean()))
        wt.append((r"\multirow{3}{*}{" + lab + "}" if inp == "white" else "") + f" & {nm} & " + " & ".join(cells) + r" \\")
wt += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("input.tex", wt)
for d in DS:
    put("probeWhite" + d, PROBE[d]["pca30_whitened"][0]); put("probePlain" + d, PROBE[d]["pca30_unwhitened"][0]); put("probeRaw" + d, PROBE[d]["raw"][0])


# ---------------------------------------------------------------- label budget numbers
bud = {}
for f in ("mars_results.jsonl", "kaggle_raw.jsonl", "budget_results.jsonl"):
    p = os.path.join(HERE, "results", f)
    for l in (open(p) if os.path.exists(p) else []):
        r = json.loads(l)
        if r.get("pca", 0) != 0 or r["epochs"] != 100 or r["model"] not in ("new", "sf", "mvit"):
            continue
        if r["model"] == "new" and (r.get("stem") != "conv" or (r.get("variant") or "full") != "no_mask"):
            continue
        bud.setdefault((r["dataset"], "ours" if r["model"] == "new" else r["model"], r["per_class"]), {})[r["seed"]] = r["OA"]
WORD = {5: "Five", 10: "Ten", 30: "Thirty", 40: "Forty", 50: "Fifty"}
for n in (5, 10, 30, 40, 50):
    gaps = []
    for d in DS:
        for m in ("ours", "sf", "mvit"):
            v = list(bud.get((d, m, n), {}).values())
            if len(v) == 3:
                put("oa" + TAG[m] + WORD[n] + d, float(np.mean(v)))
        a, b = bud.get((d, "ours", n), {}), bud.get((d, "sf", n), {})
        if len(a) == 3 and len(b) == 3:
            gaps.append(np.mean(list(a.values())) - np.mean(list(b.values())))
    if len(gaps) == 3:
        put("gapSf" + WORD[n] + "Min", min(gaps), "{:+.2f}"); put("gapSf" + WORD[n] + "Max", max(gaps), "{:+.2f}")

# placeholders so drafts compile while runs are pending
for t in ("NoGauss", "PlusMask", "NoGate"):
    for d in DS:
        N.setdefault("abl" + t + d, "[pending]")
for n in ("Five", "Ten"):
    for m in ("Ours", "Sf"):
        for d in DS:
            N.setdefault("oa" + m + n + d, "[pending]")
for k in ("gapSfFiveMin", "gapSfFiveMax"):
    N.setdefault(k, "[pending]")
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% generated by run/make_tables.py from the results files -- do not edit by hand\n")
    for k, v in sorted(N.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(N), "numbers written")
for d in DS:
    print(d, " ".join(f"{m}={stat(d, m)[0]:.2f}({stat(d, m)[2]})" for m in METHODS if stat(d, m)[2]))
for s in summary:
    print("MarsLite vs %-15s wins %d/%d mean %+.2f" % s)

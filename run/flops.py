"""FLOPs per test pixel (one 15x15 patch, UP band count), via torch.utils.flop_counter.
Reported as MFLOPs = FlopCounterMode total (2 x MACs) per pixel, matching results/flops.json."""
import json, os, sys, torch, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_exp as R
from torch.utils.flop_counter import FlopCounterMode
C, K, P = int(sys.argv[1]) if len(sys.argv) > 1 else 432, 9, 15
pca = 0 if C != 30 else 30
mk = {"new": lambda: R.SpecDelta(C, K, patch=P, stem="conv", spectral="none", stem_tokens=24), "mvit": lambda: R.make_mvit(C, K),
      "sf": lambda: R.make_sf(C, K, P), "mf": lambda: R.make_mf(C, K), "mctgcl": lambda: R.make_mctgcl(C, K, P),
      "mmformer": lambda: R.make_mmformer(C, K, P), "hybridformer": lambda: R.make_hybridformer(C, K, P),
      "ssftt": lambda: R.make_ssftt(C, K), "capsvit": lambda: R.make_capsvit(C, K, P)}
out = {}
for name, f in mk.items():
    m = f().eval(); x = R.to_model(torch.randn(2, P, P, C), name)
    name = "ours" if name == "new" else name
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x)
    out[f"UP_{name}_pca{pca}"] = round(fc.get_total_flops() / 2 / 1e6, 1)   # /2 batch
    out[f"params_{name}_pca{pca}"] = sum(p.numel() for p in m.parameters())
    print(name, out[f"UP_{name}_pca{pca}"], "MFLOPs", out[f"params_{name}_pca{pca}"], "params", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"flops_all_pca{pca}.json"), "w"), indent=1)

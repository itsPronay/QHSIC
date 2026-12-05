"""
EPNet: Engram-Parallax Network for (Mars) hyperspectral image classification.

Two branches, each built around one 2026 LLM method, fused with cross-weighted gating.

  Spectral branch  -- Spectral Engram memory (after DeepSeek "Conditional Memory via Scalable Lookup", 2026)
      The center-region spectrum (3x3 mean, all bands) is cut into band segments.  Every local band window
      ("spectral n-gram") is shape-normalized, hashed with fixed random hyperplanes (LSH) into K heads, and used
      to look up learned embedding tables  ->  a learnable, content-addressed spectral library.
      A context gate (Engram style) decides how much retrieved memory to inject into each band token.
      Then a light transformer over band tokens.

  Spatial branch   -- Parallax attention (Zuo et al., arXiv 2605.29157, 2026)
      Softmax attention = local-constant kernel regression (boundary-biased).  Parallax adds a learned
      probe rho_i = W_R x_i and reweights:  o_i = sum_j p_ij (1 + rho_i.kbar_i - rho_i.k_j) v_j
      = softmax output - Cov_p(v,k) rho_i  (local-linear correction).  Probe gain is zero-initialised, so the
      block starts exactly as softmax attention.  Non-causal, with a learnable 2-D Gaussian distance bias
      (CPFormer).  Conv stem (1x1 + depthwise 3x3) as in CPFormer SSFE / EDB-Net.

  Fusion           -- cross-weighted multiplicative fusion (MMFormer CWF, CPFormer) + auxiliary branch heads
                      (decision-level supervision against overfitting with few labels, DBTSFN).

Flags for ablation: use_engram, use_parallax.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


# ============================================================ spectral Engram
class SpectralEngram(nn.Module):
    """Hashed n-gram memory over band segments.
    x_seg: (B, T, g) raw band segments; h: (B, T, d) token states.  Returns memory injection (B, T, d)."""
    def __init__(self, g, d, orders=(2, 3), heads=4, bits=10, table=4096, dm=32, seed=0):
        super().__init__()
        self.orders, self.heads, self.table = orders, heads, table
        gen = torch.Generator().manual_seed(seed)
        for n in orders:
            # fixed random hyperplanes for sign-LSH of the window shape
            self.register_buffer(f"R{n}", torch.randn(heads, n * g, bits, generator=gen))
        self.register_buffer("pow2", 2 ** torch.arange(bits))
        self.emb = nn.ModuleList([nn.Embedding(table, dm) for _ in orders for _ in range(heads)])
        for e in self.emb:
            nn.init.normal_(e.weight, std=0.02)
        mdim = len(orders) * heads * dm
        self.k = nn.Linear(mdim, d, bias=False)
        self.v = nn.Linear(mdim, d, bias=False)
        self.nh, self.nk = RMSNorm(d), RMSNorm(d)
        self.conv = nn.Conv1d(d, d, 3, padding=1, groups=d)        # short local conv (as in Engram)
        nn.init.zeros_(self.conv.weight); nn.init.zeros_(self.conv.bias)
        self.last_gate = None

    @torch.no_grad()
    def _indices(self, x_seg, n):
        B, T, g = x_seg.shape
        # symmetric window of n segments around each position (non-causal for spectra)
        left = (n - 1) // 2
        pad = F.pad(x_seg.transpose(1, 2), (left, n - 1 - left), mode="replicate").transpose(1, 2)
        win = pad.unfold(1, n, 1).permute(0, 1, 3, 2).reshape(B, T, n * g)       # (B, T, n*g)
        win = win - win.mean(-1, keepdim=True)                                   # continuum/offset removal
        win = win / (win.norm(dim=-1, keepdim=True) + 1e-6)                      # shape only
        R = getattr(self, f"R{n}")                                               # (H, n*g, bits)
        bits = (torch.einsum("btc,hcz->bthz", win, R) > 0).long()               # (B, T, H, bits)
        code = (bits * self.pow2).sum(-1)                                        # (B, T, H)
        pos = torch.arange(T, device=x_seg.device).view(1, T, 1)
        salt = torch.arange(self.heads, device=x_seg.device).view(1, 1, -1)
        return (code * 1000003 + pos * 7919 + salt * 104729 + n * 31) % self.table

    def forward(self, x_seg, h):
        mem, i = [], 0
        for n in self.orders:
            idx = self._indices(x_seg, n)
            for hd in range(self.heads):
                mem.append(self.emb[i](idx[..., hd])); i += 1
        m = torch.cat(mem, -1)                                                   # (B, T, mdim)
        k, v = self.nk(self.k(m)), self.v(m)
        gate = torch.sigmoid((self.nh(h) * k).sum(-1, keepdim=True) / math.sqrt(h.shape[-1]))
        self.last_gate = gate.detach()
        y = gate * v
        return y + self.conv(y.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, d, attn, drop=0.1, ratio=2):
        super().__init__()
        self.n1, self.attn, self.n2 = nn.LayerNorm(d), attn, nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * ratio), nn.GELU(), nn.Dropout(drop), nn.Linear(d * ratio, d))

    def forward(self, x, **kw):
        x = x + self.attn(self.n1(x), **kw)
        return x + self.mlp(self.n2(x))


class MHSA(nn.Module):
    def __init__(self, d, heads=4, drop=0.1):
        super().__init__()
        self.m = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)

    def forward(self, x, **kw):
        return self.m(x, x, x, need_weights=False)[0]


class SpectralBranch(nn.Module):
    def __init__(self, n_bands, d=64, g=8, depth=2, use_engram=True):
        super().__init__()
        self.g = g
        self.T = math.ceil(n_bands / g)
        self.pad = self.T * g - n_bands
        self.embed = nn.Linear(g, d)
        self.pos = nn.Parameter(torch.zeros(1, self.T, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.engram = SpectralEngram(g, d) if use_engram else None
        self.blocks = nn.ModuleList([Block(d, MHSA(d)) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)

    def forward(self, s):                                   # s: (B, L)
        s = F.pad(s, (0, self.pad), mode="replicate") if self.pad else s
        seg = s.view(s.shape[0], self.T, self.g)
        h = self.embed(seg) + self.pos
        if self.engram is not None:
            h = h + self.engram(seg, h)
        for b in self.blocks:
            h = b(h)
        return self.norm(h.mean(1))


# ============================================================ spatial Parallax
class ParallaxAttention(nn.Module):
    """Non-causal Parallax attention with Gaussian distance bias.
    o_i = sum_j p_ij (1 + t_bar_i - t_ij) v_j,  t_ij = rho_i . k_j,  t_bar_i = sum_j p_ij t_ij."""
    def __init__(self, d, P, heads=4, drop=0.1, parallax=True):
        super().__init__()
        self.h, self.dh, self.parallax = heads, d // heads, parallax
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        ys, xs = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
        c = torch.stack([ys, xs], -1).view(-1, 2).float()
        self.register_buffer("d2", torch.cdist(c, c) ** 2)
        self.log_sigma = nn.Parameter(torch.full((heads,), math.log(P / 2)))
        if parallax:
            self.r = nn.Linear(d, d, bias=False)
            self.r_norm = RMSNorm(self.dh)
            self.r_gain = nn.Parameter(torch.zeros(heads))   # zero -> exactly softmax at init
        self.last_corr = None

    def forward(self, x, **kw):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-2, -1) * self.dh ** -0.5
        logits = logits - self.d2 / (2 * torch.exp(2 * self.log_sigma).view(1, -1, 1, 1))
        p = logits.softmax(-1)                                                   # (B, h, N, N)
        if self.parallax:
            rho = self.r_norm(self.r(x).view(B, N, self.h, self.dh).transpose(1, 2))
            rho = rho * self.r_gain.view(1, -1, 1, 1)
            t = rho @ k.transpose(-2, -1) * self.dh ** -0.5                     # (B, h, N, N)
            tbar = (p * t).sum(-1, keepdim=True)
            w = p * (1 + tbar - t)
            self.last_corr = ((w - p) @ v).norm(dim=-1).mean(1).detach()         # (B, N) correction size
        else:
            w = p
        o = (self.drop(w) @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(o)


class SpatialBranch(nn.Module):
    def __init__(self, in_ch, P, d=64, depth=2, use_parallax=True):
        super().__init__()
        self.P = P
        self.stem = nn.Sequential(nn.Conv2d(in_ch, d, 1), nn.BatchNorm2d(d), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1, groups=d), nn.BatchNorm2d(d), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, P * P, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, ParallaxAttention(d, P, parallax=use_parallax))
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.center = (P * P) // 2

    def forward(self, x):                                   # x: (B, P, P, C)
        h = self.stem(x.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            h = b(h)
        return self.norm(h[:, self.center])


# ============================================================ full model
class EPNet(nn.Module):
    def __init__(self, n_bands, pca, n_classes, P=13, d=64, use_engram=True, use_parallax=True):
        super().__init__()
        self.spe = SpectralBranch(n_bands, d, use_engram=use_engram)
        self.spa = SpatialBranch(pca, P, d, use_parallax=use_parallax)
        self.w_spe = nn.Linear(d, d)   # spectral -> weights for spatial
        self.w_spa = nn.Linear(d, d)   # spatial  -> weights for spectral
        self.fuse = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.2), nn.Linear(2 * d, n_classes))
        self.aux_spe = nn.Linear(d, n_classes)
        self.aux_spa = nn.Linear(d, n_classes)

    def forward(self, patch, spec, aux=False):
        fs, fp = self.spe(spec), self.spa(patch)
        fp_m = fp * torch.sigmoid(self.w_spe(fs)) + fp      # cross-weighted fusion (MMFormer CWF style)
        fs_m = fs * torch.sigmoid(self.w_spa(fp)) + fs
        out = self.fuse(torch.cat([fp_m, fs_m], -1))
        if aux:
            return out, self.aux_spa(fp), self.aux_spe(fs)
        return out

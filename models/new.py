"""
SpecDelta: delta-rule spectral memory + gated spatial attention for HSI classification.

Input : patch tensor (B, P, P, bands)   e.g. (64, 9, 9, 200) for Indian Pines
Output: logits (B, n_classes)

Pipeline
  1. Each pixel's spectrum is split into band groups -> spectral tokens.
  2. Spectral stage: Gated delta-rule memory (decoupled erase/write gates, channel-wise
     decay, optional redundancy-aware erase) reads the bands in order.  Linear in #bands.
  3. Spatial stage: pixel features of the patch + CLS token -> gated softmax attention.
  4. Classify from CLS.

Ablation flags (all in SpecDelta.__init__):
  spectral='delta' | 'attn'      delta memory vs softmax attention over bands
  tied=True                      single scalar beta for erase+write  (= Gated DeltaNet)
  redundancy=False               turn off redundancy-aware erase
  gated=False                    no sigmoid gate after spatial attention
  norm='ln' | 'dyt'              LayerNorm vs Dynamic Tanh
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------- norms
class DyT(nn.Module):
    """Dynamic Tanh (Zhu et al., CVPR 2025): drop-in LayerNorm replacement."""
    def __init__(self, d, alpha0=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha0))
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias


def make_norm(d, kind):
    return DyT(d) if kind == "dyt" else nn.LayerNorm(d)


# ----------------------------------------------------------- spectral memory
class SpectralDeltaMemory(nn.Module):
    """
    Gated delta rule over spectral tokens.
    State S (per head): dk x dk matrix mapping keys -> values.

      S <- Diag(a_t) S                                  channel-wise decay (KDA-style)
      v_hat = S^T k_t                                   what memory already stores at k_t
      S <- S - (e_t * k_t) v_hat^T                      erase  (key-side, channel-wise gate e_t)
      S <- S + k_t (w_t * v_t)^T                        write  (value-side, channel-wise gate w_t)
      o_t = S^T q_t

    tied=True  -> e_t = w_t = beta_t (scalar): reduces to Gated DeltaNet.
    redundancy -> e_t is raised when v_t is similar to v_hat (band already explained),
                  so redundant bands overwrite instead of stacking up.
    """
    def __init__(self, d, heads=4, tied=False, redundancy=True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.tied, self.redundancy = tied, redundancy
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.decay = nn.Linear(d, d)
        nn.init.constant_(self.decay.bias, 3.0)            # start near a=0.95 (slow forgetting)
        if tied:
            self.beta = nn.Linear(d, heads)
        else:
            self.erase = nn.Linear(d, d)
            self.write = nn.Linear(d, d)
        if redundancy:
            self.red_scale = nn.Parameter(torch.ones(heads))
        self.out_gate = nn.Linear(d, d)
        self.o_norm = nn.LayerNorm(self.dk)
        self.o = nn.Linear(d, d)

    def forward(self, x):                                   # x: (N, T, d)
        N, T, d = x.shape
        h, dk = self.h, self.dk
        q = F.normalize(self.q(x).view(N, T, h, dk), dim=-1)
        k = F.normalize(self.k(x).view(N, T, h, dk), dim=-1)
        v = self.v(x).view(N, T, h, dk)
        a = torch.sigmoid(self.decay(x)).view(N, T, h, dk)
        if self.tied:
            beta = torch.sigmoid(self.beta(x)).view(N, T, h, 1).expand(N, T, h, dk)
            e_all, w_all = beta, beta
        else:
            e_all = torch.sigmoid(self.erase(x)).view(N, T, h, dk)
            w_all = torch.sigmoid(self.write(x)).view(N, T, h, dk)

        S = x.new_zeros(N, h, dk, dk)
        outs = []
        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]           # (N, h, dk)
            S = S * a[:, t].unsqueeze(-1)                    # decay key channels
            v_hat = torch.einsum("nhk,nhkv->nhv", kt, S)
            e = e_all[:, t]
            if self.redundancy:
                sim = F.cosine_similarity(v_hat, vt, dim=-1, eps=1e-6).unsqueeze(-1)
                e = torch.sigmoid(torch.logit(e.clamp(1e-4, 1 - 1e-4))
                                  + self.red_scale.view(1, h, 1) * sim)
            S = S - torch.einsum("nhk,nhv->nhkv", e * kt, v_hat)          # erase
            S = S + torch.einsum("nhk,nhv->nhkv", kt, w_all[:, t] * vt)   # write
            outs.append(torch.einsum("nhk,nhkv->nhv", qt, S))
        o = torch.stack(outs, 1)                             # (N, T, h, dk)
        o = self.o_norm(o).reshape(N, T, d) * F.silu(self.out_gate(x))
        return self.o(o)


# ------------------------------------------------------------ gated attention
class GatedAttention(nn.Module):
    """Softmax MHSA + head-specific elementwise sigmoid gate after SDPA
    (Qiu et al., NeurIPS 2025). Set store_attn=True to keep weights for sink analysis."""
    def __init__(self, d, heads=4, gated=True):
        super().__init__()
        self.h, self.dh, self.gated = heads, d // heads, gated
        self.qkv = nn.Linear(d, 3 * d)
        self.gate = nn.Linear(d, d) if gated else None
        self.proj = nn.Linear(d, d)
        self.store_attn, self.last_attn = False, None

    def forward(self, x):                                   # x: (B, N, d)
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1) * self.dh ** -0.5).softmax(-1)
        if self.store_attn:
            self.last_attn = attn.detach()
        o = (attn @ v).transpose(1, 2).reshape(B, N, C)
        if self.gated:
            o = o * torch.sigmoid(self.gate(x))
        return self.proj(o)


# ------------------------------------------------------------------- blocks
class Block(nn.Module):
    def __init__(self, d, mixer, norm="ln", mlp_ratio=2):
        super().__init__()
        self.n1, self.mix = make_norm(d, norm), mixer
        self.n2 = make_norm(d, norm)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp_ratio), nn.GELU(),
                                 nn.Linear(d * mlp_ratio, d))

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


# -------------------------------------------------------------------- model
class SpecDelta(nn.Module):
    def __init__(self, bands, n_classes, patch=9, d=64, group=8,
                 spec_layers=3, spat_layers=1, heads=4,
                 spectral="delta", tied=False, redundancy=True,
                 gated=True, norm="ln"):
        super().__init__()
        self.bands = bands
        self.group, self.patch = group, patch
        self.T = math.ceil(bands / group)
        self.pad = self.T * group - bands

        self.embed = nn.Linear(group, d)
        self.band_pos = nn.Parameter(torch.zeros(1, self.T, d))

        def spec_mixer():
            if spectral == "delta":
                return SpectralDeltaMemory(d, heads, tied=tied, redundancy=redundancy)
            return GatedAttention(d, heads, gated=False)    # softmax baseline over bands
        self.spec = nn.ModuleList([Block(d, spec_mixer(), norm) for _ in range(spec_layers)])
        self.spec_norm = make_norm(d, norm)

        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pix_pos = nn.Parameter(torch.zeros(1, patch * patch + 1, d))
        self.spat = nn.ModuleList([Block(d, GatedAttention(d, heads, gated), norm)
                                   for _ in range(spat_layers)])
        self.head = nn.Sequential(make_norm(d, norm), nn.Linear(d, n_classes))

        for p in (self.band_pos, self.cls, self.pix_pos):
            nn.init.trunc_normal_(p, std=0.02)

    def forward(self, x):                                   # x: (B, P, P, bands)
        B, P, P2, C = x.shape
        if P != P2:
            raise ValueError(f"SpecDelta requires a square spatial patch, got ({P}, {P2})")
        if P != self.patch:
            raise ValueError(f"SpecDelta expects patch size {self.patch}, got {P}")
        if C != self.bands:
            raise ValueError(f"SpecDelta expects {self.bands} bands, got {C}")
        x = x.reshape(B * P * P2, C)
        if self.pad:
            x = F.pad(x, (0, self.pad))
        t = self.embed(x.view(-1, self.T, self.group)) + self.band_pos
        for blk in self.spec:
            t = blk(t)
        f = self.spec_norm(t).mean(1).view(B, P * P2, -1)   # one feature per pixel
        z = torch.cat([self.cls.expand(B, -1, -1), f], 1) + self.pix_pos
        for blk in self.spat:
            z = blk(z)
        return self.head(z[:, 0])


if __name__ == "__main__":
    # shape / param check, Indian Pines-like input
    m = SpecDelta(bands=200, n_classes=16, patch=9)
    x = torch.randn(4, 9, 9, 200)
    y = m(x)
    print("out:", tuple(y.shape), "| params: %.1fK" % (sum(p.numel() for p in m.parameters()) / 1e3))
    y.sum().backward()
    print("backward ok")
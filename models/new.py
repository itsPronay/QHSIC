"""
SpecDelta v2: center-guided spectral delta memory + Gaussian-biased gated spatial attention
for hyperspectral image classification.

Input : patch (B, P, P, C)  -- C = raw z-scored bands (or PCA components; both work)
Output: logits (B, n_classes)

What changed from v1, and which papers it comes from
  1. Spatial branch gets a conv stem (1x1 spectral mixing + depthwise 3x3 spatial)
     instead of averaging per-pixel features                    [CPFormer SSFE, EDB-Net, LCTNet]
  2. Spectral branch runs on the 3x3 CENTER REGION only, not all P*P pixels
     (more accurate, ~P^2/1 cheaper)                             [SS-Mamba center region]
  3. Center pixel is the query; attention gets a learnable 2-D Gaussian
     distance bias (near pixels count more)                      [CPFormer CP-DMA]
  4. No CLS token: classify from the center-query output         [CPFormer, MViT]
  5. Multiplicative (Hadamard) spectral x spatial fusion         [CPFormer, SS-Mamba modulation]
  6. Conv feed-forward in spatial blocks (local mixing)          [DSFEFormer CGFFN, MCMTN]
  7. Train-time random masking of neighbor tokens, center kept   [MViT]
  8. Dropout before the head

Ablation flags (SpecDelta.__init__):
  stem       'conv' | 'attn' | 'delta'   spectral front end on every pixel (see SpectralStem)
  spectral   'delta' | 'attn' | 'none'
  tied       True  -> Gated DeltaNet (scalar erase = write)
  redundancy False -> no redundancy-aware erase
  gated      False -> no sigmoid gate after attention
  gauss      False -> no Gaussian distance bias
  mask_ratio 0.0   -> no train-time masking
  norm       'ln' | 'dyt'
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================================================================== norms
class DyT(nn.Module):
    def __init__(self, d, alpha0=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha0))
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias


def make_norm(d, kind):
    return DyT(d) if kind == "dyt" else nn.LayerNorm(d)


# =========================================================== spectral memory
class SpectralDeltaMemory(nn.Module):
    """Gated delta rule over spectral tokens, decoupled channel-wise erase/write gates,
    channel-wise decay, optional redundancy-aware erase.  (Same as v1.)"""
    def __init__(self, d, heads=4, tied=False, redundancy=True):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.tied, self.redundancy = tied, redundancy
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.decay = nn.Linear(d, d)
        nn.init.constant_(self.decay.bias, 3.0)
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

    def forward(self, x):                                   # (N, T, d)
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
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            S = S * a[:, t].unsqueeze(-1)
            v_hat = torch.einsum("nhk,nhkv->nhv", kt, S)
            e = e_all[:, t]
            if self.redundancy:
                sim = F.cosine_similarity(v_hat, vt, dim=-1, eps=1e-6).unsqueeze(-1)
                e = torch.sigmoid(torch.logit(e.clamp(1e-4, 1 - 1e-4))
                                  + self.red_scale.view(1, h, 1) * sim)
            S = S - torch.einsum("nhk,nhv->nhkv", e * kt, v_hat)
            S = S + torch.einsum("nhk,nhv->nhkv", kt, w_all[:, t] * vt)
            outs.append(torch.einsum("nhk,nhkv->nhv", qt, S))
        o = torch.stack(outs, 1)
        o = self.o_norm(o).reshape(N, T, d) * F.silu(self.out_gate(x))
        return self.o(o)


# ============================================================ attention bits
class GaussianBias(nn.Module):
    """Learnable per-head 2-D Gaussian distance prior: bias_ij = -|p_i - p_j|^2 / (2 sigma_h^2)."""
    def __init__(self, P, heads):
        super().__init__()
        ys, xs = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
        c = torch.stack([ys, xs], -1).view(-1, 2).float()
        self.register_buffer("d2", torch.cdist(c, c) ** 2)              # (N, N)
        self.log_sigma = nn.Parameter(torch.full((heads,), math.log(P / 2)))

    def forward(self, rows=None):
        d2 = self.d2 if rows is None else self.d2[rows]
        sig2 = torch.exp(2 * self.log_sigma).view(-1, 1, 1)
        return -d2.unsqueeze(0) / (2 * sig2)                            # (h, Nq, N)


class GatedAttention(nn.Module):
    """MHSA with optional additive bias, optional query subset, sigmoid output gate."""
    def __init__(self, d, heads=4, gated=True, attn_drop=0.0):
        super().__init__()
        self.h, self.dh, self.gated = heads, d // heads, gated
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.gate = nn.Linear(d, d) if gated else None
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(attn_drop)
        self.store_attn, self.last_attn = False, None

    def forward(self, x, q_idx=None, bias=None):            # x: (B, N, d)
        B, N, C = x.shape
        xq = x if q_idx is None else x[:, q_idx]
        Nq = xq.shape[1]
        q = self.q(xq).view(B, Nq, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(x).view(B, N, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-2, -1) * self.dh ** -0.5
        if bias is not None:
            logits = logits + bias.unsqueeze(0)
        attn = logits.softmax(-1)
        if self.store_attn:
            self.last_attn = attn.detach()
        o = (self.drop(attn) @ v).transpose(1, 2).reshape(B, Nq, C)
        if self.gated:
            o = o * torch.sigmoid(self.gate(xq))
        return self.proj(o)


class ConvFFN(nn.Module):
    """Linear -> depthwise 3x3 over the patch grid -> GELU -> Linear."""
    def __init__(self, d, P, ratio=2, drop=0.0):
        super().__init__()
        self.P = P
        self.fc1 = nn.Linear(d, d * ratio)
        self.dw = nn.Conv2d(d * ratio, d * ratio, 3, padding=1, groups=d * ratio)
        self.fc2 = nn.Linear(d * ratio, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                                   # (B, P*P, d)
        B, N, _ = x.shape
        y = self.fc1(x)
        y = y.transpose(1, 2).reshape(B, -1, self.P, self.P)
        y = self.dw(y).flatten(2).transpose(1, 2)
        return self.fc2(self.drop(F.gelu(y)))


# ==================================================================== blocks
class SpectralBlock(nn.Module):
    def __init__(self, d, mixer, norm, drop):
        super().__init__()
        self.n1, self.mix = make_norm(d, norm), mixer
        self.n2 = make_norm(d, norm)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


class SpatialBlock(nn.Module):
    def __init__(self, d, P, heads, gated, norm, drop):
        super().__init__()
        self.n1 = make_norm(d, norm)
        self.attn = GatedAttention(d, heads, gated, attn_drop=drop)
        self.n2 = make_norm(d, norm)
        self.ffn = ConvFFN(d, P, drop=drop)

    def forward(self, x, bias=None):
        x = x + self.attn(self.n1(x), bias=bias)
        return x + self.ffn(self.n2(x))



# ============================================================ spectral stem
class SpectralStem(nn.Module):
    """Front end applied to EVERY pixel's raw spectrum before any spatial mixing.

    kind='conv'  : 1x1 conv over all bands (order-free linear mix)      [baseline]
    kind='attn'  : band-group tokens -> softmax attention over bands    [control]
    kind='delta' : band-group tokens -> gated delta-rule memory, read in
                   wavelength order                                      [proposed]
    Followed in all cases by depthwise 3x3 + pointwise 1x1 (local spatial mixing).
    Output: (B, d, P, P)
    """
    def __init__(self, bands, d, kind="conv", tokens=24, heads=8,
                 tied=False, redundancy=True, norm="ln", drop=0.1):
        super().__init__()
        self.kind = kind
        if kind == "conv":
            self.mix = nn.Sequential(nn.Conv2d(bands, d, 1, bias=False), nn.BatchNorm2d(d), nn.GELU())
        else:
            self.group = math.ceil(bands / tokens)
            self.T = math.ceil(bands / self.group)
            self.pad = self.T * self.group - bands
            self.embed = nn.Linear(self.group, d)
            self.band_pos = nn.Parameter(torch.zeros(1, self.T, d))
            nn.init.trunc_normal_(self.band_pos, std=0.02)
            mixer = (SpectralDeltaMemory(d, heads, tied=tied, redundancy=redundancy)
                     if kind == "delta" else _SelfAttn(d, heads))
            self.block = SpectralBlock(d, mixer, norm, drop)
            self.out_norm = make_norm(d, norm)
            self.post = nn.Sequential(nn.BatchNorm2d(d), nn.GELU())
        self.spatial = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1, groups=d, bias=False),
            nn.Conv2d(d, d, 1, bias=False), nn.BatchNorm2d(d), nn.GELU())

    def forward(self, x):                                   # x: (B, P, P, C)
        B, P, P2, C = x.shape
        if self.kind == "conv":
            z = self.mix(x.permute(0, 3, 1, 2))
        else:
            s = x.reshape(B * P * P2, C)                     # one sequence per pixel
            if self.pad:
                s = F.pad(s, (0, self.pad))
            t = self.embed(s.view(-1, self.T, self.group)) + self.band_pos
            t = self.block(t)
            f = self.out_norm(t).mean(1)                     # (B*P*P, d)
            z = self.post(f.view(B, P, P2, -1).permute(0, 3, 1, 2))
        return self.spatial(z)

# ===================================================================== model
class SpecDelta(nn.Module):
    def __init__(self, bands, n_classes, patch=11, d=64, heads=4,
                 spec_tokens=24, spec_layers=2, spat_layers=2, center=3,
                 spectral="delta", tied=False, redundancy=True,
                 gated=True, gauss=True, mask_ratio=0.5, norm="ln", drop=0.1,
                 stem="conv", stem_tokens=24, stem_heads=8):
        super().__init__()
        assert patch % 2 == 1 and center % 2 == 1 and center <= patch
        self.P, self.N, self.c = patch, patch * patch, patch * patch // 2
        self.center, self.mask_ratio, self.spectral = center, mask_ratio, spectral

        # ---- spatial branch: conv stem (spectral 1x1 mix, then local 3x3) ----
        self.stem = SpectralStem(bands, d, kind=stem, tokens=stem_tokens, heads=stem_heads,
                                 tied=tied, redundancy=redundancy, norm=norm, drop=drop)
        self.pos = nn.Parameter(torch.zeros(1, self.N, d))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.gbias = GaussianBias(patch, heads) if gauss else None
        self.spat = nn.ModuleList([SpatialBlock(d, patch, heads, gated, norm, drop)
                                   for _ in range(spat_layers)])
        self.pool_norm = make_norm(d, norm)
        self.center_pool = GatedAttention(d, heads, gated)  # center pixel = sole query

        # ---- spectral branch: center region spectrum as a band sequence ----
        if spectral != "none":
            self.group = math.ceil(bands / spec_tokens)
            self.T = math.ceil(bands / self.group)
            self.pad = self.T * self.group - bands
            self.spec_embed = nn.Linear(self.group, d)
            self.band_pos = nn.Parameter(torch.zeros(1, self.T, d))

            def mixer():
                if spectral == "delta":
                    return SpectralDeltaMemory(d, heads, tied=tied, redundancy=redundancy)
                return _SelfAttn(d, heads)
            self.spec = nn.ModuleList([SpectralBlock(d, mixer(), norm, drop)
                                       for _ in range(spec_layers)])
            self.spec_norm = make_norm(d, norm)
            self.fuse_gate = nn.Linear(d, d)
            self.fuse_scale = nn.Parameter(torch.zeros(1))   # branch starts at 0

        self.head = nn.Sequential(make_norm(d, norm), nn.Dropout(drop), nn.Linear(d, n_classes))
        for p in (self.pos, self.mask_token):
            nn.init.trunc_normal_(p, std=0.02)
        if spectral != "none":
            nn.init.trunc_normal_(self.band_pos, std=0.02)

    # ------------------------------------------------------------------ parts
    def _spatial(self, x):                                  # x: (B, P, P, C)
        B = x.shape[0]
        z = self.stem(x).flatten(2).transpose(1, 2)        # (B, N, d)
        if self.training and self.mask_ratio > 0:            # MViT-style, center never masked
            keep = torch.rand(B, self.N, 1, device=z.device) >= self.mask_ratio
            keep[:, self.c] = True
            z = torch.where(keep, z, self.mask_token.expand(B, self.N, -1))
        z = z + self.pos
        bias = self.gbias() if self.gbias is not None else None
        for blk in self.spat:
            z = blk(z, bias)
        cb = self.gbias(rows=[self.c]) if self.gbias is not None else None
        f = self.center_pool(self.pool_norm(z), q_idx=[self.c], bias=cb)
        return f.squeeze(1) + z[:, self.c]                   # (B, d)

    def _spectral(self, x):                                 # x: (B, P, P, C)
        r, s = self.P // 2, self.center // 2
        spec = x[:, r - s:r + s + 1, r - s:r + s + 1].mean((1, 2))        # (B, C)
        if self.pad:
            spec = F.pad(spec, (0, self.pad))
        t = self.spec_embed(spec.view(-1, self.T, self.group)) + self.band_pos
        for blk in self.spec:
            t = blk(t)
        return self.spec_norm(t).mean(1)                    # (B, d)

    def forward(self, x):
        f = self._spatial(x)
        if self.spectral != "none":
            g = self._spectral(x)
            f = f + self.fuse_scale * (f * torch.sigmoid(self.fuse_gate(g)) + g)
        return self.head(f)


class _SelfAttn(nn.Module):
    """Plain softmax attention over spectral tokens (baseline for spectral='attn')."""
    def __init__(self, d, heads):
        super().__init__()
        self.a = GatedAttention(d, heads, gated=False)

    def forward(self, x):
        return self.a(x)


# ============================================================== augmentation
def augment(x):
    """Random flips + 90-degree rotations of (B, P, P, C) patches. Use on training batches only."""
    if torch.rand(1) < 0.5:
        x = x.flip(1)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(1, 2))


if __name__ == "__main__":
    for bands, nc in [(103, 9), (200, 16)]:
        m = SpecDelta(bands, nc, patch=11)
        x = torch.randn(8, 11, 11, bands)
        y = m(augment(x))
        y.sum().backward()
        m.eval()
        print(f"bands={bands}: out {tuple(m(x).shape)} | params {sum(p.numel() for p in m.parameters())/1e3:.1f}K")
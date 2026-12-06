"""
Learnable CRISM band-depth units ("spectral-parameter layer") for MarsLite.

Planetary scientists map CRISM minerals with summary parameters that measure the depth of
known absorptions relative to a local continuum (Viviano-Beck et al., JGR Planets 2014):
    BD = 1 - R(center) / continuum,  continuum = mean(R(left shoulder), R(right shoulder)).
Here each unit k computes that quantity on reflectance with a learnable center c_k, half-width
w_k (shoulder distance) and sampling width s_k (all in micrometres). Reflectance at a
wavelength is read with a normalized Gaussian window over the band axis, so every quantity is
differentiable in c, w and s. Units are initialized at absorptions used for the minerals of
the HyMars scenes and then trained with the labels.

The input of MarsLite is z-scored per band, so reflectance is recovered exactly from the
per-band mean and std of the scene (buffers).
"""
import math
import torch
import torch.nn as nn

# (center um, half-width um, target) -- initial values near CRISM summary parameters
CRISM_UNITS = [
    (1.32, 0.25, "Fe2+ in plagioclase / olivine wing (BD1300)"),
    (1.75, 0.10, "sulfate, e.g. bassanite / gypsum (BD1750)"),
    (1.85, 0.20, "low-Ca pyroxene 2-um band onset (LCP)"),
    (1.93, 0.10, "H2O combination band, hydrated minerals (BD1900)"),
    (2.13, 0.12, "monohydrated sulfate (BD2100)"),
    (2.19, 0.06, "Al-OH, allophane / beidellite (BD2190)"),
    (2.21, 0.075, "Al-OH, illite / muscovite (BD2210)"),
    (2.30, 0.10, "Fe/Mg-OH, smectite / serpentine / high-Ca pyroxene (D2300)"),
    (2.355, 0.05, "Fe/Mg-OH, chlorite / prehnite / epidote (BD2355)"),
    (2.50, 0.12, "Mg carbonate, analcime (BD2500)"),
    (3.00, 0.20, "H2O / OH fundamental, hydration (BD3000)"),
    (3.42, 0.15, "carbonate (BD3400)"),
]


def crism_wavelengths(n_bands, last_um=3.93, step_um=0.00655):
    """Approximate band centres of the HyMars cubes: contiguous CRISM IR-detector bands
    ending at 3.93 um with 6.55 nm spacing (the 3-um hydration minimum then falls on the
    observed deepest absorption, a consistency check done on all three scenes)."""
    return [last_um - (n_bands - 1 - i) * step_um for i in range(n_bands)]


class BandDepth(nn.Module):
    def __init__(self, wavelengths, mean, std, units=CRISM_UNITS, sigma_um=0.013):
        super().__init__()
        self.register_buffer("wl", torch.tensor(wavelengths, dtype=torch.float32))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.c = nn.Parameter(torch.tensor([u[0] for u in units], dtype=torch.float32))
        self.log_w = nn.Parameter(torch.log(torch.tensor([u[1] for u in units], dtype=torch.float32)))
        self.log_s = nn.Parameter(torch.full((len(units),), math.log(sigma_um)))
        self.K = len(units)

    def _read(self, r, pos, s):                       # r: (N, C) reflectance, pos/s: (K,)
        g = torch.exp(-0.5 * ((self.wl[None, :] - pos[:, None]) / s[:, None]) ** 2)
        g = g / (g.sum(1, keepdim=True) + 1e-8)
        return r @ g.t()                              # (N, K)

    def forward(self, x):                             # x: (B, C, H, W), z-scored
        B, C, H, W = x.shape
        r = x.permute(0, 2, 3, 1).reshape(-1, C) * self.std + self.mean
        w, s = self.log_w.exp(), self.log_s.exp()
        rc = self._read(r, self.c, s)
        cont = 0.5 * (self._read(r, self.c - w, s) + self._read(r, self.c + w, s))
        bd = 1.0 - rc / cont.clamp_min(1e-4)
        return bd.view(B, H, W, self.K).permute(0, 3, 1, 2)


class MixWithBandDepth(nn.Module):
    """Drop-in replacement for MarsLite's per-pixel spectral projection (1x1 conv, BN, GELU):
    act(bn(conv(x) + proj(bn_bd(BD(x))))). The projection of the band depths is zero-initialized,
    so training starts from the baseline and uses the band depths only as far as they help.
    Still per pixel, so exact fast evaluation holds."""
    def __init__(self, mix, bd, d):
        super().__init__()
        self.conv, self.bn, self.act = mix[0], mix[1], mix[2]
        self.bd = bd
        self.bd_norm = nn.BatchNorm2d(bd.K)
        self.bd_proj = nn.Conv2d(bd.K, d, 1, bias=False)
        nn.init.zeros_(self.bd_proj.weight)          # start exactly at the baseline projection

    def forward(self, x):
        return self.act(self.bn(self.conv(x) + self.bd_proj(self.bd_norm(self.bd(x)))))

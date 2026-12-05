"""
Pilot backbones for testing mHC (Manifold-Constrained Hyper-Connections, DeepSeek, arXiv 2512.24880)
on hyperspectral patch classification.

One transformer block type, three ways of wiring the residual stream:
  res : standard pre-norm residual (single stream)            x <- x + F(x)
  hc  : hyper-connections, unconstrained (n streams)          X <- H_res X + H_post^T F(H_pre X)
  mhc : hyper-connections with H_res projected onto doubly-stochastic matrices (Sinkhorn-Knopp),
        H_pre = sigmoid, H_post = 2*sigmoid                    (as in the mHC paper)

Input : (B, P, P, C) patch.  Output: logits.  Classification from the center-pixel token.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-norm transformer block body F(x) (attention + MLP), WITHOUT the outer residual.
    The inner attn->mlp residual is kept so one 'layer' = one standard block."""
    def __init__(self, d, heads=4, mlp_ratio=2, drop=0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp_ratio), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(d * mlp_ratio, d))

    def forward(self, x):
        h = self.n1(x)
        a = self.attn(h, h, h, need_weights=False)[0]
        return a + self.mlp(self.n2(x + a))


def sinkhorn(logits, iters=20):
    """Project exp(logits) onto (approximately) doubly-stochastic matrices. logits: (..., n, n)."""
    log_p = logits
    for _ in range(iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)   # rows sum to 1
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)   # cols sum to 1
    return log_p.exp()


class HyperConn(nn.Module):
    """Dynamic + static hyper-connection mapping for one layer.
    X: (B, n, T, d).  Returns H_pre (B,n), H_post (B,n), H_res (B,n,n)."""
    def __init__(self, n, d, layer_idx, constrained):
        super().__init__()
        self.n, self.constrained = n, constrained
        self.norm = nn.LayerNorm(n * d)
        self.phi = nn.Linear(n * d, n + n + n * n, bias=False)
        nn.init.zeros_(self.phi.weight)
        self.alpha = nn.Parameter(torch.full((3,), 0.01))
        eye = torch.eye(n)
        if constrained:
            # sigmoid(0)=0.5 pre weights; 2*sigmoid(0)=1 post; near-identity residual mixing
            self.b_pre = nn.Parameter(torch.zeros(n))
            self.b_post = nn.Parameter(torch.zeros(n))
            self.b_res = nn.Parameter(eye * 4.0)
        else:
            # HC (Zhu et al. 2024) init: pre picks stream (layer_idx mod n), post = 1, res = I
            pre = torch.zeros(n); pre[layer_idx % n] = 1.0
            self.b_pre = nn.Parameter(pre)
            self.b_post = nn.Parameter(torch.ones(n))
            self.b_res = nn.Parameter(eye.clone())

    def forward(self, X):
        B, n, T, d = X.shape
        # token-pooled stream summary drives the dynamic part (per sample)
        z = self.norm(X.mean(2).reshape(B, n * d))
        raw = self.phi(z)
        if not self.constrained:
            raw = torch.tanh(raw)
        r_pre, r_post, r_res = raw[:, :n], raw[:, n:2 * n], raw[:, 2 * n:].view(B, n, n)
        h_pre = self.alpha[0] * r_pre + self.b_pre
        h_post = self.alpha[1] * r_post + self.b_post
        h_res = self.alpha[2] * r_res + self.b_res
        if self.constrained:
            h_pre = torch.sigmoid(h_pre)
            h_post = 2 * torch.sigmoid(h_post)
            h_res = sinkhorn(h_res)
        return h_pre, h_post, h_res


class HSINet(nn.Module):
    def __init__(self, bands, n_classes, patch=9, d=64, depth=8, heads=4, mode="res", n_streams=4,
                 drop=0.1):
        super().__init__()
        self.mode, self.n, self.P, self.depth = mode, n_streams, patch, depth
        self.embed = nn.Linear(bands, d)
        self.pos = nn.Parameter(torch.zeros(1, patch * patch, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(depth)])
        if mode in ("hc", "mhc"):
            self.hcs = nn.ModuleList([HyperConn(n_streams, d, i, constrained=(mode == "mhc"))
                                      for i in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)
        self.center = (patch * patch) // 2
        self.record = False       # when True, store per-layer center features + mixing matrices
        self.feats, self.H = [], []

    def forward(self, x):                                   # x: (B, P, P, C)
        B = x.shape[0]
        h = self.embed(x.reshape(B, self.P * self.P, -1)) + self.pos
        if self.record:
            self.feats, self.H = [h[:, self.center].detach()], []
        if self.mode == "res":
            for blk in self.blocks:
                h = h + blk(h)
                if self.record:
                    self.feats.append(h[:, self.center].detach())
            out = h
        else:
            X = h.unsqueeze(1).expand(B, self.n, *h.shape[1:]).contiguous()  # (B, n, T, d)
            for blk, hc in zip(self.blocks, self.hcs):
                h_pre, h_post, h_res = hc(X)
                inp = torch.einsum("bn,bntd->btd", h_pre, X)
                f = blk(inp)
                X = torch.einsum("bmn,bntd->bmtd", h_res, X) + h_post[:, :, None, None] * f.unsqueeze(1)
                if self.record:
                    self.feats.append(X.sum(1)[:, self.center].detach())
                    self.H.append(h_res.detach())
            out = X.sum(1)
        return self.head(self.norm(out[:, self.center]))

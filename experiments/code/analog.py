"""Analog comparison network: intensity from learned comparisons with reference storms.

Architecture. A shared ResNet-18 encoder E maps a storm-centred IR image to e = E(x) (512-d). A direct head gives
an absolute estimate f(e). A pair head h gives the intensity difference between a query q and a reference r,
    D(q, r) = s * (h(e_q, e_r) - h(e_r, e_q)) / 2,   h(a, b) = MLP([a - b, a * b]),
which is antisymmetric by construction: D(q, r) = -D(r, q) and D(x, x) = 0.

Training. Each step passes one concatenated batch through the encoder (so batch-norm statistics are shared) and
combines (i) the direct loss on the uniform part of the batch and (ii) the pair loss
(D(q, r) - (y_q - y_r))^2 on queries drawn with tempered inverse-frequency weights (w ~ p(y)^-beta) and references
from other training storms whose intensity offset is spread uniformly over [-W, W]. Both images are randomly rotated
about the storm centre.

Inference. Starting from y0 = f(e_q), each refinement step draws K references from the bank (training storms only)
with labels spread evenly over [y_t - W, y_t + W] and sets y_{t+1} = mean_r (y_r + D(q, r)). The spread of the
K analog estimates is a by-product.
"""
import math

import numpy as np
import torch
import torch.nn as nn

import nets as N


class AnalogNet(nn.Module):
    def __init__(self, scale=30.0, hidden=256):
        super().__init__()
        self.cnn = N.CNN()
        self.pair = nn.Sequential(nn.Linear(1024, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.scale = scale

    def embed(self, x):
        return self.cnn(x)

    def diff(self, eq, er):
        a = self.pair(torch.cat([eq - er, eq * er], -1)).squeeze(-1)
        b = self.pair(torch.cat([er - eq, er * eq], -1)).squeeze(-1)
        return self.scale * (a - b) / 2


class ReferenceSampler:
    """References from other storms with label offsets uniform in [-W, W] around a target label."""

    def __init__(self, y, sid, idx, rng, tol=2.5):
        self.idx = np.asarray(idx)
        order = np.argsort(y[self.idx])
        self.sorted_idx, self.sorted_y = self.idx[order], y[self.idx][order]
        self.sid, self.rng, self.tol = sid, rng, tol

    def draw(self, targets, exclude_sid=None, tries=6):
        out = np.empty(len(targets), int)
        for i, t in enumerate(targets):
            for k in range(tries):
                tt = t + self.rng.uniform(-self.tol, self.tol) * (1 + k)
                lo = np.searchsorted(self.sorted_y, tt - self.tol)
                hi = np.searchsorted(self.sorted_y, tt + self.tol)
                if hi <= lo:
                    j = int(np.clip(np.searchsorted(self.sorted_y, tt), 0, len(self.sorted_y) - 1))
                    lo, hi = max(0, j - 3), min(len(self.sorted_y), j + 4)
                c = self.sorted_idx[self.rng.integers(lo, hi)]
                if exclude_sid is None or self.sid[c] != exclude_sid[i]:
                    break
            out[i] = c
        return out


def tempered_weights(y, beta, bin_kt=5.0):
    b = np.floor(y / bin_kt).astype(int)
    _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
    w = cnt[inv].astype(np.float64) ** (-beta)
    return w / w.sum()


@torch.no_grad()
def refine(model, eq, y0, bank_e, bank_y, W=30.0, K=64, steps=3, rng=None, batch=256, dev="cpu"):
    """Iterative analog refinement on precomputed embeddings. Returns final estimates and the analog spread."""
    rng = rng or np.random.default_rng(0)
    order = np.argsort(bank_y)
    sy, se = bank_y[order], bank_e[order]
    est = np.asarray(y0, np.float64).copy()
    spread = np.zeros(len(est))
    offs = np.linspace(-W, W, K)
    bank_t = torch.from_numpy(se).to(dev)
    for _ in range(steps):
        new = np.empty_like(est)
        for a in range(0, len(est), batch):
            q = torch.from_numpy(eq[a:a + batch]).to(dev)
            tgt = est[a:a + batch, None] + offs[None, :]
            j = np.clip(np.searchsorted(sy, tgt + rng.uniform(-1.0, 1.0, tgt.shape)), 0, len(sy) - 1)
            r = bank_t[torch.from_numpy(j.reshape(-1)).to(dev)]
            qq = q[:, None, :].expand(-1, K, -1).reshape(-1, q.shape[-1])
            d = model.diff(qq, r).reshape(len(q), K).cpu().numpy()
            cand = sy[j] + d
            new[a:a + batch] = cand.mean(1)
            spread[a:a + batch] = cand.std(1)
        est = new
    return est, spread


def rotation(n, rng, dev):
    return torch.from_numpy(rng.uniform(0, 2 * math.pi, n).astype(np.float32)).to(dev)

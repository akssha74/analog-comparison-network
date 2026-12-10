"""Analog and trend comparison network: the analog network of analog.py with comparisons inside the same storm.

Trend pairs. A partner of an image is another image of the same storm taken at most L hours before or after it
(another satellite at the same time included). The trend head predicts the intensity change y_q - y_p with the same
antisymmetric form as the pair head; with trend="shared" the pair head itself is trained on these pairs.

Inference. The single-image estimate G (direct head, analog refinement and gate) of every image in the causal
history [t - H, t] of the same storm is carried forward by the predicted change,
    y_t = sum_j w_j (G_j + T(x_t, x_j)) / sum_j w_j,   T(x, x) = 0,
so that earlier estimates are moved by the change seen in the images instead of being averaged as they are.
"""
import numpy as np
import torch
import torch.nn as nn

import analog as A


class TrendNet(A.AnalogNet):
    def __init__(self, scale=30.0, hidden=256, trend="head"):
        super().__init__(scale, hidden)
        self.trend_mode = trend
        if trend == "head":
            self.trend = nn.Sequential(nn.Linear(1024, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def diff_trend(self, eq, er):
        if self.trend_mode != "head":
            return self.diff(eq, er)
        a = self.trend(torch.cat([eq - er, eq * er], -1)).squeeze(-1)
        b = self.trend(torch.cat([er - eq, er * eq], -1)).squeeze(-1)
        return self.scale * (a - b) / 2


def hours(times):
    return np.array([np.datetime64(t) for t in times]).astype("datetime64[h]").astype(np.int64)


def windows(sid, hrs, lo, hi, self_pair=True):
    """CSR (indptr, idx): for each row i, the rows j of the same storm with hrs[i] + lo <= hrs[j] <= hrs[i] + hi."""
    sid, hrs = np.asarray(sid), np.asarray(hrs)
    order = np.lexsort((hrs, sid))
    s_sorted, t_sorted = sid[order], hrs[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    lists = [None] * len(sid)
    for a, b in zip(starts, ends):
        ts, ix = t_sorted[a:b], order[a:b]
        l, h = np.searchsorted(ts, ts + lo, "left"), np.searchsorted(ts, ts + hi, "right")
        for k in range(b - a):
            c = ix[l[k]:h[k]]
            lists[ix[k]] = c if self_pair else c[c != ix[k]]
    indptr = np.r_[0, np.cumsum([len(c) for c in lists])]
    return indptr, (np.concatenate(lists) if len(lists) else np.empty(0, int)).astype(np.int64)


def history_pairs(sid, times, H):
    """Flat (query, earlier) pairs over the causal history [t - H, t] of every row, the row itself included."""
    indptr, idx = windows(sid, hours(times), -H, 0)
    q = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return q, idx


@torch.no_grad()
def trend_diffs(models_embs, q, r, batch=65536):
    """T(x_q, x_r) averaged over (model, embeddings) members."""
    d = np.zeros(len(q))
    for m, e in models_embs:
        e = torch.from_numpy(np.asarray(e, np.float32))
        for a in range(0, len(q), batch):
            d[a:a + batch] += m.diff_trend(e[q[a:a + batch]], e[r[a:a + batch]]).numpy()
    return d / len(models_embs)


def carry_forward(G, q, r, d, n, lag=None, tau=None):
    """sum_j w_j (G_j + d_qj) / sum_j w_j per query, with w = exp(-lag / tau) (uniform without tau)."""
    w = np.ones(len(q)) if tau is None else np.exp(-lag / tau)
    return np.bincount(q, w * (G[r] + d), n) / np.bincount(q, w, n)

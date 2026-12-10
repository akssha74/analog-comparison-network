"""Development screen of temporal context on blend and val storms (no protected data).

For each image, the history is every image of the same storm taken at most H hours earlier (including other satellites
at the same time). Two causal uses of the history are compared on the saved single-image outputs:
  smooth    the mean of a model's estimates over the history;
  compare   the mean over the history of (estimate of the earlier image + D(current, earlier)), where D is the analog
            network's pair head averaged over seeds, so the earlier estimates are carried forward by the predicted
            intensity change instead of being averaged as they are.

Usage: temporal_dev.py [--family analog_v3_] [--seeds 0 1 2]
"""
import argparse
import json

import numpy as np
import torch

import common as C
import eval_dev as E
import refine_dev as R

H_GRID = [0, 3, 6, 9, 12, 18, 24]


def histories(keys, H):
    """For each row, the indices of rows of the same storm with time in [t - H h, t]."""
    sid = np.array([k.split("|")[0] for k in keys])
    t = np.array([np.datetime64(k.split("|")[1]) for k in keys]).astype("datetime64[h]").astype(np.int64)
    out = [None] * len(keys)
    for s in np.unique(sid):
        idx = np.flatnonzero(sid == s)
        idx = idx[np.argsort(t[idx], kind="stable")]
        ts = t[idx]
        for a, i in enumerate(idx):
            lo = np.searchsorted(ts, ts[a] - H, "left")
            hi = np.searchsorted(ts, ts[a], "right")
            out[i] = idx[lo:hi]
    return out


@torch.no_grad()
def pair_diffs(models, hist):
    """D(current, earlier) for every history pair, averaged over seeds. Returns flat (query, ref, d) arrays."""
    q = np.concatenate([np.full(len(h), i) for i, h in enumerate(hist)])
    r = np.concatenate(hist)
    d = np.zeros(len(q))
    for m, dd, _ in models:
        e = torch.from_numpy(dd["emb"].astype(np.float32))
        for a in range(0, len(q), 65536):
            d[a:a + 65536] += m.diff(e[q[a:a + 65536]], e[r[a:a + 65536]]).numpy()
    return q, r, d / len(models)


def main(fam, seeds):
    sel = np.load(C.RES / f"select_{fam}ens{len(seeds)}.npz")
    keys, role, y = sel["keys"], sel["role"], sel["y"].astype(np.float64)
    sid = np.array([k.split("|")[0] for k in keys])
    bl, va = role == "blend", role == "val"
    base = {"M": sel[f"{fam}ens{len(seeds)}__gated"], "C": sel["cnn_e18_ens3"], "B": sel["cnn_bmc_e18_ens3"]}
    models = [R.load(f"{fam}seed{s}") for s in seeds]
    res = {}
    for H in H_GRID:
        hist = histories(keys, H)
        q, r, d = pair_diffs(models, hist)
        n = np.bincount(q, minlength=len(y))
        for name, p in base.items():
            res[f"{name}:smooth{H}"] = np.bincount(q, p[r], len(y)) / n
        res[f"M:compare{H}"] = np.bincount(q, base["M"][r] + d, len(y)) / n
        res[f"C:compare{H}"] = np.bincount(q, base["C"][r] + d, len(y)) / n
        print(f"H {H:2d}h  pairs/image {len(q) / len(y):5.1f}", flush=True)
    out = {}
    for name, p in res.items():
        out[name] = {rl: {a: round(b, 3) for a, b in C.metrics(y[m], p[m]).items()} for rl, m in (("blend", bl), ("val", va))}
    ref = res["C:smooth0"]
    for name in ("M:compare12", "M:compare24", "M:smooth12", "C:smooth12", "C:compare12"):
        out[name]["val"]["minus_C0"] = E.bootstrap_diff(y[va], res[name][va], ref[va], sid[va])
    (C.RES / f"temporal_dev_{fam}ens{len(seeds)}.json").write_text(json.dumps(out, indent=1))
    for name in res:
        v, b = out[name]["val"], out[name]["blend"]
        print(f"{name:14s} blend {b['rmse']:6.3f} maj {b['rmse_major']:6.2f} | val {v['rmse']:6.3f} ts {v['rmse_ts']:5.2f} "
              f"h12 {v['rmse_h12']:5.2f} maj {v['rmse_major']:6.2f} bias_maj {v['bias_major']:+6.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="analog_v3_")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    main(a.family, a.seeds)

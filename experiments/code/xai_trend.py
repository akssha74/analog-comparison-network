"""Trend explanation: integrated gradients from the same storm's earlier image.

For a query image at time t and the same storm's image at t - L (same satellite when there is one), the earlier
image is rotated about the centre to its best match with the query (xai.align) and used both as the integrated-
gradients baseline and as the second argument of the trend head. Because T(x, x) = 0, the attributions sum to the
predicted change T(x_t, x_{t-L}) in kt, so each map reads as "where the storm changed in the last L hours".

Faithfulness: query pixels are replaced by the earlier image's pixels in order of attribution or in random order, as
in xai.py.

Usage: xai_trend.py <model-name> [--per-band N] [--lag L]
Writes experiments/results/xai_trend_<model>[_test].json and _examples.npz.
"""
import argparse
import json

import numpy as np
import torch
from captum.attr import IntegratedGradients

import common as C
import nets as N
import select_trend as ST
import train_cnn_seq as S
import xai as XA


def main(name, per_band, lag, seed=0, split="val", tag=""):
    """Queries and their earlier images from development val storms (split="val") or from the primary test years
    (split="test", called only by the freeze script)."""
    dev = N.device()
    rng = np.random.default_rng(seed)
    model = ST.load(name)[0].to(dev).eval()
    if split == "test":
        X, rows = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
        pool = np.arange(len(rows))
    else:
        X, rows = C.load_hursat(C.DEV_YEARS)
        pool = np.flatnonzero([C.storm_role(r["sid"]) == "val" for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    prev = S.frame_index(rows, (int(lag),))[:, 0]
    pool = pool[prev[pool] >= 0]
    centre = C.CENTRE["hursat"]
    bands = {"ts": (25, 64), "h12": (64, 96), "major": (96, 999)}
    q_idx = np.concatenate([rng.choice(pool[(y[pool] >= lo) & (y[pool] < hi)], per_band, replace=False) for lo, hi in bands.values()])
    r_idx = prev[q_idx]

    def fwd(x, er):
        return model.diff_trend(model.embed(x)[1], er)

    ig = IntegratedGradients(fwd)
    ring_id = np.digitize(XA.radius_map(128, centre), XA.RING_EDGES) - 1
    out = dict(d=[], sum_attr=[], rings=[], del_attr=[], del_rand=[])
    ex = dict(xq=[], xr=[], attr=[])
    for a in range(0, len(q_idx), 16):
        qi, ri = q_idx[a:a + 16], r_idx[a:a + 16]
        xq = N.prep(X[qi], centre).to(dev)
        xr = XA.align(xq, N.prep(X[ri], centre).to(dev), centre)
        with torch.no_grad():
            er = model.embed(xr)[1]
            d = fwd(xq, er)
        attr = ig.attribute(xq, baselines=xr, additional_forward_args=(er,), n_steps=48, internal_batch_size=48)
        am = attr.sum(1).detach().cpu().numpy()
        out["d"] += d.cpu().numpy().tolist()
        out["sum_attr"] += am.reshape(len(am), -1).sum(1).tolist()
        out["rings"] += [np.bincount(ring_id.ravel(), m.ravel(), len(XA.RING_EDGES) - 1)[:len(XA.RING_EDGES) - 1].tolist() for m in am]
        flat_a = np.abs(am).reshape(len(am), -1)
        for mode in ("attr", "rand"):
            curves = []
            for j in range(len(qi)):
                rank = np.argsort(-flat_a[j]) if mode == "attr" else rng.permutation(flat_a.shape[1])
                xs = []
                for f in XA.FRACTIONS:
                    m = torch.zeros(128 * 128, device=dev)
                    m[torch.from_numpy(rank[:int(f * len(rank))]).to(dev)] = 1
                    m = m.view(1, 128, 128)
                    xs.append(xq[j] * (1 - m) + xr[j] * m)
                with torch.no_grad():
                    curves.append(fwd(torch.stack(xs), er[j:j + 1].expand(len(xs), -1)).cpu().numpy().tolist())
            out[f"del_{mode}"] += curves
        ex["xq"].append(xq[:, 0].cpu().numpy().astype(np.float16))
        ex["xr"].append(xr[:, 0].cpu().numpy().astype(np.float16))
        ex["attr"].append(am.astype(np.float16))
        print(f"{a + len(qi)}/{len(q_idx)}", flush=True)
    d, s = np.array(out["d"]), np.array(out["sum_attr"])
    dy = (y[q_idx] - y[r_idx]).astype(np.float64)
    dl_a, dl_r = np.array(out["del_attr"]), np.array(out["del_rand"])
    big = np.abs(d) >= 2.0
    sg = np.sign(d)[:, None]
    frac = lambda c: (sg * c)[big].mean(0) / np.abs(c[big, 0]).mean()
    budgets = {}
    for f in (0.01, 0.02):
        k = int(np.flatnonzero(np.isclose(XA.FRACTIONS, f))[0])
        budgets[f"{f:.2f}"] = dict(removed_attr=round(float(1 - frac(dl_a)[k]), 3), removed_rand=round(float(1 - frac(dl_r)[k]), 3),
                                   share_queries_attr_removes_more=round(float(np.mean((sg[:, 0] * (dl_a[:, k] - dl_r[:, k]))[big] < 0)), 3))
    summary = dict(model=name, split=split, lag_h=lag, n=len(d), n_scored=int(big.sum()), min_abs_change_scored=2.0,
                   faithfulness=budgets, completeness_max_abs_err=float(np.abs(s - d).max()),
                   completeness_mean_abs_err=float(np.abs(s - d).mean()),
                   change_rmse=float(np.sqrt(np.mean((d - dy) ** 2))), change_rms=float(np.sqrt(np.mean(dy ** 2))),
                   change_corr=float(np.corrcoef(d, dy)[0, 1]),
                   deletion_attr=frac(dl_a).round(3).tolist(), deletion_rand=frac(dl_r).round(3).tolist())
    stem = f"xai_trend_{tag}{name}" + ("_test" if split == "test" else "")
    (C.RES / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(C.RES / f"{stem}_examples.npz", **{k: np.concatenate(v) for k, v in ex.items()},
                        y_q=y[q_idx], y_r=y[r_idx], d=d, q_idx=q_idx, r_idx=r_idx, del_attr=dl_a, del_rand=dl_r,
                        rings=np.array(out["rings"]))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--per-band", type=int, default=100)
    ap.add_argument("--lag", type=float, default=12.0)
    a = ap.parse_args()
    main(a.name, a.per_band, a.lag)

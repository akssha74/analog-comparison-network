"""Contrastive integrated gradients for the analog comparison network (development val storms only).

For a query q and a reference r from a training storm, r is first rotated about the storm centre to the orientation
that best matches q inside the disk. Integrated gradients of D(x, r) along the straight path from r to q then
attribute the predicted difference to pixels. Because D(r, r) = 0, the attributions sum to D(q, r) in kt
(completeness), so each map reads as "where the query looks stronger or weaker than its analog".

Faithfulness: pixels of q are replaced by the aligned reference's pixels in order of attribution (largest first) or in
random order; the faster D falls toward 0 under attribution order, the more faithful the map.

Usage: xai.py <model-name> [--per-band N] [--offset KT]
Writes experiments/results/xai_<model>.json and experiments/results/xai_<model>_examples.npz.
"""
import argparse
import json
import math

import numpy as np
import torch
from captum.attr import IntegratedGradients

import analog as A
import common as C
import nets as N

RING_EDGES = np.array([0, 6, 12, 18, 24, 32, 40, 50, 63])
FRACTIONS = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])


def align(xq, xr, centre, n_ang=36):
    """Rotate each reference (B,2,H,W) about the centre to minimise the squared Tb difference to its query."""
    best, best_err = xr.clone(), torch.full((len(xr),), float("inf"), device=xr.device)
    for k in range(n_ang):
        ang = torch.full((len(xr),), 2 * math.pi * k / n_ang, device=xr.device)
        rr = N.rotate(xr, ang, centre) if k else xr
        err = ((rr[:, 0] - xq[:, 0]) ** 2).flatten(1).sum(1)
        better = err < best_err
        best[better], best_err[better] = rr[better], err[better]
    return best


def radius_map(n, centre):
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.hypot(yy - centre, xx - centre)


def main(name, per_band, offset, seed=0, split="val", tag=""):
    """Queries from development val storms (split="val") or from the primary test years (split="test", called only by
    freeze_and_test.py); references always from development train storms."""
    dev = N.device()
    rng = np.random.default_rng(seed)
    ck = torch.load(C.MODELS / f"{name}.pt", map_location=dev, weights_only=False)
    model = A.AnalogNet(scale=ck["config"]["window"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    Xd, rows = C.load_hursat(C.DEV_YEARS)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    yd = np.array([r["wind"] for r in rows], np.float32)
    tr = np.flatnonzero(role == "train")
    if split == "test":
        Xq, qrows = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
        yq = np.array([r["wind"] for r in qrows], np.float32)
        pool = np.arange(len(yq))
    else:
        Xq, yq, pool = Xd, yd, np.flatnonzero(role == "val")
    centre = C.CENTRE["hursat"]
    bands = {"ts": (25, 64), "h12": (64, 96), "major": (96, 999)}
    q_idx = np.concatenate([rng.choice(pool[(yq[pool] >= lo) & (yq[pool] < hi)], per_band, replace=False) for lo, hi in bands.values()])
    order = tr[np.argsort(yd[tr])]
    targets = yq[q_idx] - offset
    r_idx = order[np.clip(np.searchsorted(yd[order], targets + rng.uniform(-2.5, 2.5, len(targets))), 0, len(order) - 1)]

    def fwd(x, er):
        return model.diff(model.embed(x)[1], er)

    ig = IntegratedGradients(fwd)
    rad = radius_map(128, centre)
    ring_id = np.digitize(rad, RING_EDGES) - 1
    out = dict(d=[], sum_attr=[], delta=[], rings=[], del_attr=[], del_rand=[], y_q=[], y_r=[])
    ex = dict(xq=[], xr=[], attr=[])
    for a in range(0, len(q_idx), 16):
        qi, ri = q_idx[a:a + 16], r_idx[a:a + 16]
        xq = N.prep(Xq[qi], centre).to(dev)
        xr = align(xq, N.prep(Xd[ri], centre).to(dev), centre)
        with torch.no_grad():
            er = model.embed(xr)[1]
            d = fwd(xq, er)
        attr, delta = ig.attribute(xq, baselines=xr, additional_forward_args=(er,), n_steps=48, internal_batch_size=48,
                                   return_convergence_delta=True)
        am = attr.sum(1).detach().cpu().numpy()
        out["d"] += d.cpu().numpy().tolist()
        out["sum_attr"] += am.reshape(len(am), -1).sum(1).tolist()
        out["delta"] += delta.detach().cpu().numpy().tolist()
        out["rings"] += [np.bincount(ring_id.ravel(), m.ravel(), len(RING_EDGES) - 1)[:len(RING_EDGES) - 1].tolist() for m in am]
        out["y_q"] += yq[qi].tolist()
        out["y_r"] += yd[ri].tolist()
        flat_a = np.abs(am).reshape(len(am), -1)
        for mode in ("attr", "rand"):
            curves = []
            for j in range(len(qi)):
                rank = np.argsort(-flat_a[j]) if mode == "attr" else rng.permutation(flat_a.shape[1])
                xs = []
                for f in FRACTIONS:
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
    rings = np.array(out["rings"])
    dl_a, dl_r = np.array(out["del_attr"]), np.array(out["del_rand"])
    frac = lambda c: c.mean(0) / c[:, 0].mean()
    budgets = {}
    for f in (0.01, 0.02):
        k = int(np.flatnonzero(np.isclose(FRACTIONS, f))[0])
        budgets[f"{f:.2f}"] = dict(removed_attr=round(float(1 - frac(dl_a)[k]), 3), removed_rand=round(float(1 - frac(dl_r)[k]), 3),
                                   share_queries_attr_removes_more=round(float(np.mean(np.sign(d) * (dl_r[:, k] - dl_a[:, k]) > 0)), 3))
    summary = dict(
        model=name, split=split, n=len(d), offset_kt=offset, ring_edges_px=RING_EDGES.tolist(), fractions=FRACTIONS.tolist(),
        faithfulness=budgets,
        mean_D=float(d.mean()), completeness_max_abs_err=float(np.abs(s - d).max()), completeness_mean_abs_err=float(np.abs(s - d).mean()),
        ring_share={b: (rings[i * per_band:(i + 1) * per_band].mean(0) / d[i * per_band:(i + 1) * per_band].mean()).round(3).tolist()
                    for i, b in enumerate(bands)},
        deletion_attr=frac(dl_a).round(3).tolist(), deletion_rand=frac(dl_r).round(3).tolist(),
        deletion_auc_attr=float(np.trapezoid(frac(dl_a), FRACTIONS)), deletion_auc_rand=float(np.trapezoid(frac(dl_r), FRACTIONS)))
    stem = f"xai_{tag}{name}" + ("_test" if split == "test" else "")
    (C.RES / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(C.RES / f"{stem}_examples.npz", **{k: np.concatenate(v) for k, v in ex.items()},
                        y_q=np.array(out["y_q"]), y_r=np.array(out["y_r"]), d=d, q_idx=q_idx, r_idx=r_idx,
                        del_attr=dl_a, del_rand=dl_r, rings=rings)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--per-band", type=int, default=100)
    ap.add_argument("--offset", type=float, default=20.0)
    a = ap.parse_args()
    main(a.name, a.per_band, a.offset)

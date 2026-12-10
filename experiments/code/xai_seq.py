"""Contrastive integrated gradients for the sequence analog network.

As xai.py, but queries and references are sequences (current image and the same storm's images 6, 12 and 24 h
earlier). The reference sequence is rotated about the centre to the angle that best matches the query's current image
and serves both as the integrated-gradients baseline and as the second argument of the pair head, so the
attributions over all frames sum to D(q, r) in kt. The attribution is split by frame (share of D from the current
image and from each earlier image) and by radius on the current image.

Faithfulness: pixels of the query sequence (all frames) are replaced by the aligned reference's in order of
attribution or in random order.

Usage: xai_seq.py <model-name> [--per-band N] [--offset KT]
"""
import argparse
import json

import numpy as np
import torch
from captum.attr import IntegratedGradients

import common as C
import nets as N
import train_analog_seq as TAS
import train_cnn_seq as S
import xai as XA


def main(name, per_band, offset, seed=0, split="val", tag=""):
    dev = N.device()
    rng = np.random.default_rng(seed)
    model = TAS.load(name)[0].to(dev).eval()
    Xd, rows = C.load_hursat(C.DEV_YEARS)
    fd = S.frame_index(rows)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    yd = np.array([r["wind"] for r in rows], np.float32)
    tr = np.flatnonzero(role == "train")
    if split == "test":
        Xq, qrows = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
        fq = S.frame_index(qrows)
        yq = np.array([r["wind"] for r in qrows], np.float32)
        pool = np.arange(len(yq))
    else:
        Xq, fq, yq, pool = Xd, fd, yd, np.flatnonzero(role == "val")
    centre = C.CENTRE["hursat"]
    bands = {"ts": (25, 64), "h12": (64, 96), "major": (96, 999)}
    q_idx = np.concatenate([rng.choice(pool[(yq[pool] >= lo) & (yq[pool] < hi)], per_band, replace=False) for lo, hi in bands.values()])
    order = tr[np.argsort(yd[tr])]
    targets = yq[q_idx] - offset
    r_idx = order[np.clip(np.searchsorted(yd[order], targets + rng.uniform(-2.5, 2.5, len(targets))), 0, len(order) - 1)]

    def fwd(x, er):
        return model.diff(model.embed(x)[1], er)

    ig = IntegratedGradients(fwd)
    ring_id = np.digitize(XA.radius_map(128, centre), XA.RING_EDGES) - 1
    n_fr = 1 + len(S.LAGS)
    out = dict(d=[], sum_attr=[], frames=[], rings=[], del_attr=[], del_rand=[])
    ex = dict(xq=[], xr=[], attr=[])
    for a in range(0, len(q_idx), 16):
        qi, ri = q_idx[a:a + 16], r_idx[a:a + 16]
        xq = S.stack(Xq, qi, fq, centre).to(dev)
        xr = XA.align(xq, S.stack(Xd, ri, fd, centre).to(dev), centre)
        with torch.no_grad():
            er = model.embed(xr)[1]
            d = fwd(xq, er)
        attr = ig.attribute(xq, baselines=xr, additional_forward_args=(er,), n_steps=48, internal_batch_size=48)
        af = attr.detach().cpu().numpy().reshape(len(qi), n_fr, 2, 128, 128).sum(2)
        cur = af[:, 0]
        out["d"] += d.cpu().numpy().tolist()
        out["sum_attr"] += af.reshape(len(qi), -1).sum(1).tolist()
        out["frames"] += af.reshape(len(qi), n_fr, -1).sum(2).tolist()
        out["rings"] += [np.bincount(ring_id.ravel(), m.ravel(), len(XA.RING_EDGES) - 1)[:len(XA.RING_EDGES) - 1].tolist() for m in cur]
        flat_a = np.abs(af).reshape(len(qi), -1)
        for mode in ("attr", "rand"):
            curves = []
            for j in range(len(qi)):
                rank = np.argsort(-flat_a[j]) if mode == "attr" else rng.permutation(flat_a.shape[1])
                xs = []
                for f in XA.FRACTIONS:
                    m = torch.zeros(n_fr * 128 * 128, device=dev)
                    m[torch.from_numpy(rank[:int(f * len(rank))]).to(dev)] = 1
                    m = m.view(n_fr, 1, 128, 128).expand(-1, 2, -1, -1).reshape(2 * n_fr, 128, 128)
                    xs.append(xq[j] * (1 - m) + xr[j] * m)
                with torch.no_grad():
                    curves.append(fwd(torch.stack(xs), er[j:j + 1].expand(len(xs), -1)).cpu().numpy().tolist())
            out[f"del_{mode}"] += curves
        ex["xq"].append(xq[:, 0].cpu().numpy().astype(np.float16))
        ex["xr"].append(xr[:, 0].cpu().numpy().astype(np.float16))
        ex["attr"].append(cur.astype(np.float16))
        print(f"{a + len(qi)}/{len(q_idx)}", flush=True)
    d, s = np.array(out["d"]), np.array(out["sum_attr"])
    frames, rings = np.array(out["frames"]), np.array(out["rings"])
    dl_a, dl_r = np.array(out["del_attr"]), np.array(out["del_rand"])
    frac = lambda c: c.mean(0) / c[:, 0].mean()
    budgets = {}
    for f in (0.01, 0.02):
        k = int(np.flatnonzero(np.isclose(XA.FRACTIONS, f))[0])
        budgets[f"{f:.2f}"] = dict(removed_attr=round(float(1 - frac(dl_a)[k]), 3), removed_rand=round(float(1 - frac(dl_r)[k]), 3),
                                   share_queries_attr_removes_more=round(float(np.mean(np.sign(d) * (dl_r[:, k] - dl_a[:, k]) > 0)), 3))
    summary = dict(
        model=name, split=split, n=len(d), offset_kt=offset, lags_h=list(S.LAGS), faithfulness=budgets, mean_D=float(d.mean()),
        completeness_max_abs_err=float(np.abs(s - d).max()), completeness_mean_abs_err=float(np.abs(s - d).mean()),
        frame_share=(frames.mean(0) / d.mean()).round(3).tolist(),
        frame_share_by_band={b: (frames[i * per_band:(i + 1) * per_band].mean(0) / d[i * per_band:(i + 1) * per_band].mean()).round(3).tolist()
                             for i, b in enumerate(bands)},
        ring_share_current={b: (rings[i * per_band:(i + 1) * per_band].mean(0) / d[i * per_band:(i + 1) * per_band].mean()).round(3).tolist()
                            for i, b in enumerate(bands)},
        deletion_attr=frac(dl_a).round(3).tolist(), deletion_rand=frac(dl_r).round(3).tolist())
    stem = f"xai_seq_{tag}{name}" + ("_test" if split == "test" else "")
    (C.RES / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(C.RES / f"{stem}_examples.npz", **{k: np.concatenate(v) for k, v in ex.items()},
                        y_q=yq[q_idx], y_r=yd[r_idx], d=d, q_idx=q_idx, r_idx=r_idx, del_attr=dl_a, del_rand=dl_r,
                        rings=rings, frames=frames)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--per-band", type=int, default=100)
    ap.add_argument("--offset", type=float, default=20.0)
    a = ap.parse_args()
    main(a.name, a.per_band, a.offset)

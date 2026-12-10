"""Development comparison on val storms; blend storms are used only to fit stacking weights.

Sources are the columns of experiments/results/dev_<family>seed<k>.npz ("pred", "direct", "refined<t>"). Each source
is scored per seed and as a seed ensemble (mean over available seeds). Stacks are least-squares blends with an
intercept fitted on blend storms. Differences against the comparator carry 95% storm-cluster bootstrap intervals.

Usage: eval_dev.py [--comparator NAME] [--stack A,B ...] [--out FILE]
"""
import argparse
import json
import re

import numpy as np

import common as C

BANDS = {"all": (0, 1e9), "ts": (0, 64), "h12": (64, 96), "major": (96, 1e9)}


def load_sources():
    src = {}
    for f in sorted(C.RES.glob("dev_*seed*.npz")):
        m = re.match(r"dev_(.+?)_?seed(\d+)$", f.stem)
        fam, seed = m.group(1), int(m.group(2))
        d = np.load(f)
        cols = [c for c in d.files if c in ("pred", "direct") or c.startswith("refined")]
        for c in cols:
            name = fam if c == "pred" else f"{fam}:{c}"
            src.setdefault(name, {})[seed] = dict(keys=d["keys"], role=d["role"], y=d["y"], pred=d[c].astype(np.float64))
    return src


def aligned(src):
    ref = next(iter(next(iter(src.values())).values()))
    keys, role, y = ref["keys"], ref["role"], ref["y"].astype(np.float64)
    pos = {k: i for i, k in enumerate(keys)}
    preds = {}
    for name, seeds in src.items():
        cols = {}
        for s, d in seeds.items():
            p = np.full(len(keys), np.nan)
            idx = np.array([pos.get(k, -1) for k in d["keys"]])
            ok = idx >= 0
            p[idx[ok]] = d["pred"][ok]
            cols[s] = p
        preds[name] = cols
    return keys, role, y, preds


def storm_sse(y, p, sid_idx, n_storm):
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (y >= lo) & (y < hi)
        out[b] = (np.bincount(sid_idx[m], (p[m] - y[m]) ** 2, n_storm), np.bincount(sid_idx[m], None, n_storm),
                  np.bincount(sid_idx[m], p[m] - y[m], n_storm))
    return out


def bootstrap_diff(y, pa, pb, sid, n_boot=2000, seed=0):
    """Storm-cluster bootstrap of a-minus-b differences per band: RMSE ("diff", "lo", "hi") and absolute bias
    ("abs_bias_diff", "abs_bias_lo", "abs_bias_hi")."""
    u, sid_idx = np.unique(sid, return_inverse=True)
    sa, sb = storm_sse(y, pa, sid_idx, len(u)), storm_sse(y, pb, sid_idx, len(u))
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), n_boot)
    res = {}
    for b in BANDS:
        (ea, na, ba), (eb, _, bb) = sa[b], sb[b]
        n = w @ na
        d = np.sqrt((w @ ea) / n) - np.sqrt((w @ eb) / n)
        point = np.sqrt(ea.sum() / na.sum()) - np.sqrt(eb.sum() / na.sum())
        db = np.abs((w @ ba) / n) - np.abs((w @ bb) / n)
        pb_ = abs(ba.sum() / na.sum()) - abs(bb.sum() / na.sum())
        res[b] = dict(diff=round(float(point), 3), lo=round(float(np.nanpercentile(d, 2.5)), 3),
                      hi=round(float(np.nanpercentile(d, 97.5)), 3), abs_bias_diff=round(float(pb_), 3),
                      abs_bias_lo=round(float(np.nanpercentile(db, 2.5)), 3), abs_bias_hi=round(float(np.nanpercentile(db, 97.5)), 3))
    return res


def main(comparator, stacks, out):
    keys, role, y, preds = aligned(load_sources())
    sid = np.array([k.split("|")[0] for k in keys])
    bl, va = role == "blend", role == "val"
    table = {}
    for name, cols in preds.items():
        for s, p in cols.items():
            table[f"{name}@seed{s}"] = p
        if len(cols) > 1:
            table[f"{name}@ens{len(cols)}"] = np.mean(list(cols.values()), 0)
    for st in stacks:
        members = [max((k for k in table if k.split("@")[0] == m), key=lambda k: (k.split("@")[1].startswith("ens"), k))
                   for m in st]
        Z = np.column_stack([np.ones(len(y))] + [table[m] for m in members])
        w, *_ = np.linalg.lstsq(Z[bl], y[bl], rcond=None)
        table["stack(" + "+".join(members) + ")"] = Z @ w
        print("stack weights", members, np.round(w, 3).tolist())
    rows = {}
    for name, p in table.items():
        rows[name] = {k: round(v, 3) for k, v in C.metrics(y[va], p[va]).items()}
    comp = comparator if comparator in table else None
    if comp:
        for name, p in table.items():
            if name != comp:
                rows[name]["vs_" + comp] = bootstrap_diff(y[va], p[va], table[comp][va], sid[va])
    for name, r in sorted(rows.items(), key=lambda kv: kv[1]["rmse"]):
        extra = ""
        if comp and name != comp:
            d = r["vs_" + comp]
            extra = f"  dRMSE {d['all']['diff']:+.2f} [{d['all']['lo']:+.2f},{d['all']['hi']:+.2f}]" \
                    f"  dMajor {d['major']['diff']:+.2f} [{d['major']['lo']:+.2f},{d['major']['hi']:+.2f}]"
        print(f"{name:55s} rmse {r['rmse']:6.3f} mae {r['mae']:6.3f} bias {r['bias']:+6.2f} major {r['rmse_major']:6.2f} "
              f"bias_major {r['bias_major']:+6.2f} slope {r['slope']:.3f}{extra}")
    if out:
        (C.RES / out).write_text(json.dumps(dict(comparator=comp, n_val=int(va.sum()), n_val_storms=int(len(set(sid[va]))),
                                                 rows=rows), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparator", default="cnn@seed0")
    ap.add_argument("--stack", action="append", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.comparator, [s.split(",") for s in a.stack], a.out)

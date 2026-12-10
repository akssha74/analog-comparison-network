"""Development selection of the analog and trend estimator; settings are chosen on blend storms, scored once on val.

Method: the single-image analog estimate (seed-averaged direct head, analog refinement, gate; as select_dev.py) is
carried forward over the causal history of the same storm by the trend head (analog_t.carry_forward). The history
length H and the lag decay tau are chosen by blend RMSE.
Ablations: the single-image estimate (no history) and the same history averaged without the trend head.
Comparators: CNN, Balanced-MSE CNN and sequence-input CNN seed ensembles, each with and without causal averaging over
its own blend-selected history.

Usage: select_trend.py <family> <seed> [<seed> ...]
Writes experiments/results/select_<family>ens<k>.json and .npz.
"""
import argparse
import itertools
import json

import numpy as np
import torch

import analog_t as AT
import common as C
import eval_dev as E
import gate as G
import refine_dev as R
import select_dev as SD

REFINE = dict(W=[20.0, 30.0], K=[64, 128], T=[1, 2, 3, 4])
HIST = dict(H=[0, 3, 6, 9, 12, 18, 24], tau=[None, 6.0, 12.0, 24.0])
COMPARATORS = ("cnn_e18_", "cnn_bmc_e18_", "cnnseq_")


def load(name):
    ck = torch.load(C.MODELS / f"{name}.pt", map_location="cpu", weights_only=False)
    model = AT.TrendNet(scale=ck["config"]["window"], trend=ck["config"]["trend"]).eval()
    model.load_state_dict(ck["state_dict"])
    d = np.load(C.RES / f"dev_{name}.npz")
    return model, d, np.load(C.RES / f"bank_emb_{name}.npy").astype(np.float32)


def history(keys, Hmax=max(HIST["H"])):
    sid = np.array([k.split("|")[0] for k in keys])
    times = np.array([k.split("|")[1] for k in keys])
    q, r = AT.history_pairs(sid, times, Hmax)
    hrs = AT.hours(times)
    return q, r, (hrs[q] - hrs[r]).astype(np.float64)


def best_history(p, q, r, lag, d, y, bl):
    """(H, tau) with the lowest blend RMSE of carry_forward(p, ...); ties within 0.01 kt go to the shorter history."""
    n = len(p)
    cand = []
    for H, tau in itertools.product(HIST["H"], HIST["tau"]):
        if H == 0 and tau is not None:
            continue
        k = lag <= H
        out = AT.carry_forward(p, q[k], r[k], d[k], n, lag[k], tau)
        cand.append(dict(H=H, tau=tau, pred=out, blend_rmse=C.metrics(y[bl], out[bl])["rmse"]))
    return min(cand, key=lambda c: (round(c["blend_rmse"], 2), c["H"], c["tau"] or 1e9))


def main(fam, seeds):
    rows = C.hursat_meta(C.DEV_YEARS)
    role_all = np.array([C.storm_role(r["sid"]) for r in rows])
    bank_y = np.array([r["wind"] for r in rows], np.float64)[role_all == "train"]
    models = [load(f"{fam}seed{s}") for s in seeds]
    d0 = models[0][1]
    keys, role, y = d0["keys"], d0["role"], d0["y"].astype(np.float64)
    sid = np.array([k.split("|")[0] for k in keys])
    bl, va = role == "blend", role == "val"
    y0 = np.mean([d["direct"].astype(np.float64) for _, d, _ in models], 0)
    cand = []
    for W, K in itertools.product(REFINE["W"], REFINE["K"]):
        path = np.mean([R.refine_path(m, d["emb"].astype(np.float32), y0, be, bank_y, W, K, max(REFINE["T"]), "mean", sym=False)
                        for m, d, be in models], 0)
        for T in REFINE["T"]:
            g = G.fit(y0[bl], path[T - 1][bl], y[bl])
            p = G.apply(g, y0, path[T - 1])
            cand.append(dict(W=W, K=K, T=T, g=g, refined=path[T - 1], pred=p, blend_rmse=C.metrics(y[bl], p[bl])["rmse"]))
    single = min(cand, key=lambda c: (round(c["blend_rmse"], 2), c["T"], c["K"]))
    q, r, lag = history(keys)
    d = AT.trend_diffs([(m, dd["emb"]) for m, dd, _ in models], q, r)
    zero = np.zeros(len(q))
    trend = best_history(single["pred"], q, r, lag, d, y, bl)
    smooth = best_history(single["pred"], q, r, lag, zero, y, bl)
    tag = f"{fam}ens{len(seeds)}"
    table = {f"{tag}:trend": trend["pred"], f"{tag}:gated": single["pred"], f"{tag}:gated_smooth": smooth["pred"],
             f"{tag}:direct": y0}
    hist_sel = {f"{tag}:trend": {"H": trend["H"], "tau": trend["tau"]}, f"{tag}:gated_smooth": {"H": smooth["H"], "tau": smooth["tau"]}}
    for name in COMPARATORS:
        p, k, n = SD.family(name, range(10))
        if not n:
            continue
        assert (k == keys).all()
        sm = best_history(p, q, r, lag, zero, y, bl)
        table[f"{name}ens{n}"] = p
        table[f"{name}ens{n}:smooth"] = sm["pred"]
        hist_sel[f"{name}ens{n}:smooth"] = {"H": sm["H"], "tau": sm["tau"]}
    method = f"{tag}:trend"
    res = {}
    for name, p in table.items():
        res[name] = {a: round(b, 3) for a, b in C.metrics(y[va], p[va]).items()}
        if name != method:
            res[name]["method_minus_this"] = E.bootstrap_diff(y[va], table[method][va], p[va], sid[va])
    out = dict(family=fam, seeds=list(seeds), selected=dict(W=single["W"], K=single["K"], T=single["T"]),
               gate_knots=G.KNOTS.tolist(), gate=single["g"].round(4).tolist(), history=hist_sel, val=res)
    stem = f"select_{tag}"
    (C.RES / f"{stem}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(C.RES / f"{stem}.npz", keys=keys, role=role, y=y, **{k.replace(":", "__"): v for k, v in table.items()})
    print("selected", out["selected"], "gate", out["gate"], "history", hist_sel)
    for name, rr in sorted(res.items(), key=lambda kv: kv[1]["rmse"]):
        dd = rr.get("method_minus_this")
        extra = f"  method-this: all {dd['all']['diff']:+.2f} [{dd['all']['lo']:+.2f},{dd['all']['hi']:+.2f}] major {dd['major']['diff']:+.2f} " \
                f"[{dd['major']['lo']:+.2f},{dd['major']['hi']:+.2f}]" if dd else ""
        print(f"{name:30s} rmse {rr['rmse']:6.3f} major {rr['rmse_major']:6.2f} bias_major {rr['bias_major']:+6.2f} "
              f"h12 {rr['rmse_h12']:6.2f} ts {rr['rmse_ts']:5.2f}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("seeds", type=int, nargs="+")
    a = ap.parse_args()
    main(a.family, a.seeds)

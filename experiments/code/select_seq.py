"""Development selection of the sequence analog estimator; settings are chosen on blend storms, scored once on val.

Method: the seed-averaged direct head y0 of the sequence analog network and its analog refinement r against
training-storm reference sequences are each averaged over the causal history of the same storm (S, analog_t.carry_forward
with no change term), and the intensity gate is fitted on the averaged estimates:
    y = S(y0) + g(S(y0)) (S(r) - S(y0)).
The window W, reference count K, steps T and the history (H, tau) are chosen together by blend RMSE.
Alternative order (recorded): gate fitted on the single-image estimates, then the history average.
Ablations: the gated estimate without history; the direct head and the ungated refinement with the history stage;
the single-image analog network v3 with the history stage.
Comparators: sequence-input CNN, sequence-input Balanced-MSE CNN, CNN and Balanced-MSE CNN seed ensembles, each with
and without its own blend-selected history stage.

Usage: select_seq.py <family> <seed> [<seed> ...]
Writes experiments/results/select_<family>ens<k>.json and .npz.
"""
import argparse
import itertools
import json

import numpy as np

import analog_t as AT
import common as C
import eval_dev as E
import gate as G
import refine_dev as R
import select_dev as SD
import select_trend as ST
import train_analog_seq as TAS

COMPARATORS = ("cnnseq_", "cnnseq_bmc_", "cnn_e18_", "cnn_bmc_e18_")
SINGLE = "analog_v3_ens3__gated"


def histories():
    return [(H, tau) for H, tau in itertools.product(ST.HIST["H"], ST.HIST["tau"]) if not (H == 0 and tau is not None)]


def smoother(q, r, lag, H, tau, n):
    k = lag <= H
    z = np.zeros(int(k.sum()))
    return lambda p: AT.carry_forward(p, q[k], r[k], z, n, lag[k], tau)


def main(fam, seeds):
    rows = C.hursat_meta(C.DEV_YEARS)
    role_all = np.array([C.storm_role(r["sid"]) for r in rows])
    bank_y = np.array([r["wind"] for r in rows], np.float64)[role_all == "train"]
    models = [TAS.load(f"{fam}seed{s}") for s in seeds]
    d0 = models[0][1]
    keys, role, y = d0["keys"], d0["role"], d0["y"].astype(np.float64)
    sid = np.array([k.split("|")[0] for k in keys])
    bl, va = role == "blend", role == "val"
    n = len(y)
    y0 = np.mean([d["direct"].astype(np.float64) for _, d, _ in models], 0)
    q, r, lag = ST.history(keys)
    smooths = {h: smoother(q, r, lag, *h, n) for h in histories()}
    sy0 = {h: S(y0) for h, S in smooths.items()}
    cand, cand_single = [], []
    for W, K in itertools.product(ST.REFINE["W"], ST.REFINE["K"]):
        path = np.mean([R.refine_path(m, d["emb"].astype(np.float32), y0, be, bank_y, W, K, max(ST.REFINE["T"]), "mean", sym=False)
                        for m, d, be in models], 0)
        for T in ST.REFINE["T"]:
            rT = path[T - 1]
            g = G.fit(y0[bl], rT[bl], y[bl])
            p = G.apply(g, y0, rT)
            cand_single.append(dict(W=W, K=K, T=T, g=g, refined=rT, pred=p, blend_rmse=C.metrics(y[bl], p[bl])["rmse"]))
            for h, S in smooths.items():
                sr = S(rT)
                g = G.fit(sy0[h][bl], sr[bl], y[bl])
                p = G.apply(g, sy0[h], sr)
                cand.append(dict(W=W, K=K, T=T, H=h[0], tau=h[1], g=g, refined=sr, pred=p, blend_rmse=C.metrics(y[bl], p[bl])["rmse"]))
        print(f"W{W:.0f} K{K} done", flush=True)
    best = min(cand, key=lambda c: (round(c["blend_rmse"], 2), c["T"], c["K"], c["H"], c["tau"] or 1e9))
    single = min(cand_single, key=lambda c: (round(c["blend_rmse"], 2), c["T"], c["K"]))
    tag = f"{fam}ens{len(seeds)}"
    method = f"{tag}:smooth_gated"
    table = {method: best["pred"]}
    hist_sel = {method: {"H": best["H"], "tau": best["tau"]}}

    def add(name, p, smooth=True):
        table[name] = p
        if smooth:
            h = ST.best_history(p, q, r, lag, np.zeros(len(q)), y, bl)
            table[f"{name}:smooth"] = h["pred"]
            hist_sel[f"{name}:smooth"] = {"H": h["H"], "tau": h["tau"]}

    add(f"{tag}:gated", single["pred"])
    table[f"{tag}:refined:smooth"] = best["refined"]
    table[f"{tag}:direct:smooth"] = sy0[(best["H"], best["tau"])]
    hist_sel[f"{tag}:refined:smooth"] = hist_sel[f"{tag}:direct:smooth"] = {"H": best["H"], "tau": best["tau"]}
    table[f"{tag}:direct"] = y0
    v3 = np.load(C.RES / "select_analog_v3_ens3.npz")
    if (v3["keys"] == keys).all():
        add("analog_v3_ens3:gated", v3[SINGLE])
    for name in COMPARATORS:
        p, k, nn = SD.family(name, range(10))
        if nn:
            assert (k == keys).all()
            add(f"{name}ens{nn}", p)
    res = {}
    for name, p in table.items():
        res[name] = {a: round(b, 3) for a, b in C.metrics(y[va], p[va]).items()}
        if name != method:
            res[name]["method_minus_this"] = E.bootstrap_diff(y[va], table[method][va], p[va], sid[va])
    out = dict(family=fam, seeds=list(seeds), selected=dict(W=best["W"], K=best["K"], T=best["T"], H=best["H"], tau=best["tau"]),
               gate_knots=G.KNOTS.tolist(), gate=best["g"].round(4).tolist(), blend_rmse=round(best["blend_rmse"], 4),
               single_image_order=dict(W=single["W"], K=single["K"], T=single["T"], gate=single["g"].round(4).tolist(),
                                       blend_rmse_after_history=round(C.metrics(y[bl], table[f"{tag}:gated:smooth"][bl])["rmse"], 4)),
               history=hist_sel, method=method, val=res)
    stem = f"select_{tag}"
    (C.RES / f"{stem}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(C.RES / f"{stem}.npz", keys=keys, role=role, y=y, **{k.replace(":", "__"): v for k, v in table.items()})
    print("selected", out["selected"], "gate", out["gate"], "blend", out["blend_rmse"], "| gate-then-history blend",
          out["single_image_order"]["blend_rmse_after_history"])
    for name, rr in sorted(res.items(), key=lambda kv: kv[1]["rmse"]):
        dd = rr.get("method_minus_this")
        extra = f"  method-this: all {dd['all']['diff']:+.2f} [{dd['all']['lo']:+.2f},{dd['all']['hi']:+.2f}] major {dd['major']['diff']:+.2f} " \
                f"[{dd['major']['lo']:+.2f},{dd['major']['hi']:+.2f}]" if dd else ""
        print(f"{name:34s} rmse {rr['rmse']:6.3f} major {rr['rmse_major']:6.2f} bias_major {rr['bias_major']:+6.2f} "
              f"h12 {rr['rmse_h12']:6.2f} ts {rr['rmse_ts']:5.2f}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("seeds", type=int, nargs="+")
    a = ap.parse_args()
    main(a.family, a.seeds)

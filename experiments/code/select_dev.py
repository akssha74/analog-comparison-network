"""Development selection of the analog estimator; everything is chosen on blend storms and scored once on val storms.

For a family of analog-network seeds: the direct estimates and the refinement paths are averaged over seeds (deep
ensemble), the refinement setting (W, K, T) is chosen by blend RMSE of the gated output, and the intensity gate is
fitted on blend storms. Comparators: CNN, Balanced-MSE CNN (seed ensembles of equal size where available) and the
spectral GBM. Val differences carry 95% storm-cluster bootstrap intervals.

Usage: select_dev.py <analog-family> <seed> [<seed> ...] [--cnn cnn] [--bmc cnn_bmc]
Writes experiments/results/select_<family>_ens<k>.json and .npz.
"""
import argparse
import itertools
import json

import numpy as np

import common as C
import eval_dev as E
import gate as G
import refine_dev as R

SETTINGS = dict(W=[20.0, 30.0], K=[64, 128], T=[1, 2, 3, 4])


def family(name, seeds, col="pred"):
    ps = [np.load(C.RES / f"dev_{name}seed{s}.npz") for s in seeds if (C.RES / f"dev_{name}seed{s}.npz").exists()]
    return (np.mean([p[col].astype(np.float64) for p in ps], 0), ps[0]["keys"], len(ps)) if ps else (None, None, 0)


def main(fam, seeds, cnn, bmc):
    rows = C.hursat_meta(C.DEV_YEARS)
    role_all = np.array([C.storm_role(r["sid"]) for r in rows])
    bank_y = np.array([r["wind"] for r in rows], np.float64)[role_all == "train"]
    models = [R.load(f"{fam}seed{s}") for s in seeds]
    d0 = models[0][1]
    keys, role, y = d0["keys"], d0["role"], d0["y"].astype(np.float64)
    sid = np.array([k.split("|")[0] for k in keys])
    bl, va = role == "blend", role == "val"
    y0 = np.mean([d["direct"].astype(np.float64) for _, d, _ in models], 0)
    cand = []
    for W, K in itertools.product(SETTINGS["W"], SETTINGS["K"]):
        path = np.mean([R.refine_path(m, d["emb"].astype(np.float32), y0, be, bank_y, W, K, max(SETTINGS["T"]), "mean", sym=False)
                        for m, d, be in models], 0)
        for T in SETTINGS["T"]:
            g = G.fit(y0[bl], path[T - 1][bl], y[bl])
            p = G.apply(g, y0, path[T - 1])
            cand.append(dict(W=W, K=K, T=T, g=g, refined=path[T - 1], pred=p, blend_rmse=C.metrics(y[bl], p[bl])["rmse"]))
            print(f"W{W:.0f} K{K} T{T} blend {cand[-1]['blend_rmse']:.3f}", flush=True)
    best = min(cand, key=lambda c: (round(c["blend_rmse"], 2), c["T"], c["K"]))
    table = {f"{fam}ens{len(seeds)}:direct": y0, f"{fam}ens{len(seeds)}:refined": best["refined"],
             f"{fam}ens{len(seeds)}:gated": best["pred"]}
    for name in (cnn, bmc):
        p, k, n = family(name, range(10))
        if n:
            assert (k == keys).all()
            table[f"{name}ens{n}"] = p
    p, k, n = family("gbm_", [0])
    if n:
        table["gbm"] = p
    method = f"{fam}ens{len(seeds)}:gated"
    comp = f"{cnn}ens{family(cnn, range(10))[2]}"
    res = {}
    for name, p in table.items():
        res[name] = {a: round(b, 3) for a, b in C.metrics(y[va], p[va]).items()}
        if name != method:
            res[name]["method_minus_this"] = E.bootstrap_diff(y[va], table[method][va], p[va], sid[va])
    out = dict(family=fam, seeds=list(seeds), selected=dict(W=best["W"], K=best["K"], T=best["T"]), gate_knots=G.KNOTS.tolist(),
               gate=best["g"].round(4).tolist(), blend_rmse=round(best["blend_rmse"], 4), comparator=comp, val=res)
    stem = f"select_{fam}ens{len(seeds)}"
    (C.RES / f"{stem}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(C.RES / f"{stem}.npz", keys=keys, role=role, y=y, **{k.replace(":", "__"): v for k, v in table.items()})
    print("selected", out["selected"], "gate", out["gate"])
    for name, r in sorted(res.items(), key=lambda kv: kv[1]["rmse"]):
        d = r.get("method_minus_this")
        extra = f"  method-this: all {d['all']['diff']:+.2f} [{d['all']['lo']:+.2f},{d['all']['hi']:+.2f}] major {d['major']['diff']:+.2f} " \
                f"[{d['major']['lo']:+.2f},{d['major']['hi']:+.2f}]" if d else ""
        print(f"{name:34s} rmse {r['rmse']:6.3f} mae {r['mae']:6.3f} major {r['rmse_major']:6.2f} bias_major {r['bias_major']:+6.2f} "
              f"h12 {r['rmse_h12']:6.2f} ts {r['rmse_ts']:5.2f} slope {r['slope']:.3f}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--cnn", default="cnn_")
    ap.add_argument("--bmc", default="cnn_bmc_")
    a = ap.parse_args()
    main(a.family, a.seeds, a.cnn, a.bmc)

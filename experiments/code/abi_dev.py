"""Sensor transfer on development ABI seasons (2019-2021) without retraining.

ABI storms are split by salted hash into a reference half and an evaluation half. On the evaluation half:
  CNN zero-shot; CNN with a linear recalibration fitted on the reference half (the zero-training adaptation available
  to a direct regressor); analog estimator with the HURSAT reference bank; analog estimator with the reference bank
  replaced by the ABI reference half (no gradient update). Gates come from HURSAT blend storms (select_dev output).

Usage: abi_dev.py <analog-family> <seeds...> [--path nearest|area]
"""
import argparse
import hashlib
import json

import numpy as np
import torch

import common as C
import gate as G
import nets as N
import refine_dev as R

SALT = "tc-intensity-method-abi-dev"


def abi_half(sid):
    return "ref" if int(hashlib.sha256(f"{SALT}|{sid}".encode()).hexdigest()[:8], 16) / 2 ** 32 < 0.5 else "eval"


def embed_all(name, X, centre, dev, analog):
    ck = torch.load(C.MODELS / f"{name}.pt", map_location=dev, weights_only=False)
    if analog:
        import analog as A
        m = A.AnalogNet(scale=ck["config"]["window"]).to(dev)
        m.load_state_dict(ck["state_dict"])
        return N.predict_tta(m.cnn, X, centre, dev, 8)
    m = N.CNN().to(dev)
    m.load_state_dict(ck["state_dict"])
    return N.predict_tta(m, X, centre, dev, 8)


def main(fam, seeds, path):
    dev = N.device()
    X, rows = C.load_abi(C.ABI_TUNE, path=path)
    y = np.array([r["wind"] for r in rows], np.float64)
    half = np.array([abi_half(r["sid"]) for r in rows])
    sid = np.array([r["sid"] for r in rows])
    rf, ev = half == "ref", half == "eval"
    sel = json.loads((C.RES / f"select_{fam}ens{len(seeds)}.json").read_text())
    W, K, T, g = sel["selected"]["W"], sel["selected"]["K"], sel["selected"]["T"], np.array(sel["gate"])
    centre = C.CENTRE["abi"]
    hrows = C.hursat_meta(C.DEV_YEARS)
    hrole = np.array([C.storm_role(r["sid"]) for r in hrows])
    hbank_y = np.array([r["wind"] for r in hrows], np.float64)[hrole == "train"]
    out = {}
    cnn = np.mean([embed_all(f"cnn_seed{s}", X, centre, dev, False)[0] for s in range(3)], 0).astype(np.float64)
    out["cnn_ens3 zero-shot"] = cnn
    a, b = np.polyfit(cnn[rf], y[rf], 1)
    out["cnn_ens3 + linear recal"] = a * cnn + b
    direct, path_h, path_a = [], [], []
    for s in seeds:
        name = f"{fam}seed{s}"
        p, e = embed_all(name, X, centre, dev, True)
        np.savez_compressed(C.RES / f"abi_dev_emb_{name}{path}.npz", direct=p, emb=e.astype(np.float16))
        m, _, be = R.load(name)
        direct.append(p.astype(np.float64))
        y0 = np.asarray(p, np.float64)
        path_h.append(R.refine_path(m, e, y0, be, hbank_y, W, K, T, "mean", sym=False)[-1])
        path_a.append(R.refine_path(m, e[ev], y0[ev], e[rf], y[rf], W, K, T, "mean", sym=False)[-1])
    y0 = np.mean(direct, 0)
    out[f"{fam} direct"] = y0
    out[f"{fam} gated, HURSAT bank"] = G.apply(g, y0, np.mean(path_h, 0))
    ra = np.full(len(y), np.nan)
    ra[ev] = np.mean(path_a, 0)
    out[f"{fam} gated, ABI bank"] = np.where(ev, G.apply(g, y0, np.nan_to_num(ra)), np.nan)
    res = {}
    for k, p in out.items():
        res[k] = {a: round(b, 3) for a, b in C.metrics(y[ev], p[ev]).items()}
        r = res[k]
        print(f"{k:40s} rmse {r['rmse']:6.3f} bias {r['bias']:+6.2f} major {r['rmse_major']:6.2f} bias_major {r['bias_major']:+6.2f} "
              f"h12 {r['rmse_h12']:6.2f} ts {r['rmse_ts']:5.2f} slope {r['slope']:.3f}")
    info = dict(path=path, n_eval=int(ev.sum()), n_ref=int(rf.sum()), storms_eval=int(len(set(sid[ev]))),
                storms_ref=int(len(set(sid[rf]))), recal=[a, b], results=res)
    (C.RES / f"abi_dev_{fam}{path}.json").write_text(json.dumps(info, indent=1))
    np.savez_compressed(C.RES / f"abi_dev_{fam}{path}.npz", y=y, half=half, sid=sid, **{k.replace(" ", "_").replace(",", ""): v for k, v in out.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--path", default="nearest", choices=["nearest", "area"])
    a = ap.parse_args()
    main(a.family, a.seeds, a.path)

"""Lock the frozen method and comparators, then open the primary test set (HURSAT 2009-2015) once.

  freeze_and_test.py dryrun the same scoring pipeline on development val storms; must reproduce the selection record
  freeze_and_test.py lock   hashes the preregistration, all code, models, reference banks and the selection record
                            into research/preregistration.lock.json
  freeze_and_test.py run    verifies every hash, refuses to run twice, then scores all registered models on the
                            primary test set, runs the explanation-faithfulness check on test storms and records the
                            opening in study.json

Registered models (research/preregistration.md): method = analog family ensemble, gated; comparators = CNN ensemble,
Balanced-MSE CNN ensemble, spectral GBM; ablations = analog direct-head ensemble, analog refined (ungated).
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import analog as A
import common as C
import eval_dev as E
import gate as G
import nets as N
import refine_dev as R
import spectral as S
import xai

FAMILY, SEEDS = "analog_v3_", (0, 1, 2)
CNN = ("cnn_e18_seed0", "cnn_e18_seed1", "cnn_e18_seed2")
BMC = ("cnn_bmc_e18_seed0", "cnn_bmc_e18_seed1", "cnn_bmc_e18_seed2")
GBM = "gbm_seed0"
LOCK = C.STUDY / "research/preregistration.lock.json"
OUT = C.RES / "test_primary.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def locked_files():
    code = sorted((C.STUDY / "experiments/code").glob("*.py"))
    models = [C.MODELS / f"{FAMILY}seed{s}.pt" for s in SEEDS] + [C.MODELS / f"{m}.pt" for m in CNN + BMC] + [C.MODELS / f"{GBM}.txt"]
    banks = [C.RES / f"bank_emb_{FAMILY}seed{s}.npy" for s in SEEDS]
    sel = [C.RES / f"select_{FAMILY}ens{len(SEEDS)}.json"]
    return [C.STUDY / "research/preregistration.md", C.STUDY / "research/brief.md"] + code + models + banks + sel


def lock():
    files = locked_files()
    rec = dict(locked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               files={str(p.relative_to(C.STUDY)): sha(p) for p in files})
    LOCK.write_text(json.dumps(rec, indent=1))
    print("locked", len(files), "files")


def verify():
    rec = json.loads(LOCK.read_text())
    bad = [f for f, h in rec["files"].items() if sha(C.STUDY / f) != h]
    missing = [str(p.relative_to(C.STUDY)) for p in locked_files() if str(p.relative_to(C.STUDY)) not in rec["files"]]
    if bad or missing:
        raise SystemExit(f"lock mismatch: changed {bad}, unlocked {missing}")
    return rec


def cnn_preds(names, X, dev):
    out = []
    for n in names:
        m = N.CNN().to(dev)
        m.load_state_dict(torch.load(C.MODELS / f"{n}.pt", map_location=dev, weights_only=False)["state_dict"])
        out.append(N.predict_tta(m, X, C.CENTRE["hursat"], dev, 8)[0].astype(np.float64))
        print("predicted", n, flush=True)
    return out


GBM_CHILD = ("import sys, numpy as np, lightgbm as lgb; "
             "np.save(sys.argv[3], lgb.Booster(model_file=sys.argv[1]).predict(np.load(sys.argv[2])))")


def gbm_predict(Xf):
    """LightGBM runs in a child process: once torch has run, loading a booster in the same process segfaults on macOS
    (two OpenMP runtimes)."""
    with tempfile.TemporaryDirectory() as d:
        xin, pout = Path(d) / "X.npy", Path(d) / "p.npy"
        np.save(xin, Xf)
        subprocess.run([sys.executable, "-c", GBM_CHILD, str(C.MODELS / f"{GBM}.txt"), str(xin), str(pout)], check=True)
        return np.load(pout).astype(np.float64)


def selection():
    return json.loads((C.RES / f"select_{FAMILY}ens{len(SEEDS)}.json").read_text())


def predict(X, sel):
    """Estimates of every registered model on images X. The refinement draws reference jitter from one seeded stream
    in row order, so the estimate for an image depends on the rows predicted with it."""
    W, K, T, g = sel["selected"]["W"], sel["selected"]["K"], sel["selected"]["T"], np.array(sel["gate"])
    dev = N.device()
    drows = C.hursat_meta(C.DEV_YEARS)
    drole = np.array([C.storm_role(r["sid"]) for r in drows])
    bank_y = np.array([r["wind"] for r in drows], np.float64)[drole == "train"]
    loaded = [R.load(f"{FAMILY}seed{s}") for s in SEEDS]
    direct, embs = [], []
    for s, (m, _, _) in zip(SEEDS, loaded):
        md = A.AnalogNet(scale=m.scale).to(dev)
        md.load_state_dict(m.state_dict())
        p, e = N.predict_tta(md.cnn, X, C.CENTRE["hursat"], dev, 8)
        direct.append(p.astype(np.float64))
        embs.append(e.astype(np.float16).astype(np.float32))  # selection and gate fit used float16-stored embeddings
        print("predicted", f"{FAMILY}seed{s}", flush=True)
    y0 = np.mean(direct, 0)
    r = np.mean([R.refine_path(m, e, y0, be, bank_y, W, K, T, "mean", sym=False)[-1] for (m, _, be), e in zip(loaded, embs)], 0)
    table = {"method": G.apply(g, y0, r), "ablation_direct": y0, "ablation_refined": r}
    table["cnn_ens"] = np.mean(cnn_preds(CNN, X, dev), 0)
    table["bmc_ens"] = np.mean(cnn_preds(BMC, X, dev), 0)
    table["gbm"] = gbm_predict(S.flat(S.features(X, C.CENTRE["hursat"], dev)))
    return table


def score(table, rows):
    y = np.array([r["wind"] for r in rows], np.float64)
    sid = np.array([r["sid"] for r in rows])
    res = {}
    for k, p in table.items():
        res[k] = {a: round(b, 4) for a, b in C.metrics(y, p).items()}
        if k != "method":
            res[k]["method_minus_this"] = E.bootstrap_diff(y, table["method"], p, sid)
    return y, sid, res


def report(res):
    for k, v in res.items():
        d = v.get("method_minus_this")
        extra = f"  method-this all {d['all']['diff']:+.2f} [{d['all']['lo']:+.2f},{d['all']['hi']:+.2f}] major {d['major']['diff']:+.2f} " \
                f"[{d['major']['lo']:+.2f},{d['major']['hi']:+.2f}]" if d else ""
        print(f"{k:18s} rmse {v['rmse']:.3f} mae {v['mae']:.3f} major {v['rmse_major']:.2f} bias_major {v['bias_major']:+.2f} slope {v['slope']:.3f}{extra}")


def dryrun():
    """The test pipeline on development blend and val storms (the rows and order of the selection run), scored on val;
    it must reproduce the selection record before the lock."""
    sel = selection()
    X, rows = C.load_hursat(C.DEV_YEARS)
    ev = np.flatnonzero([C.storm_role(r["sid"]) != "train" for r in rows])
    table = predict(X[ev], sel)
    val = np.array([C.storm_role(rows[i]["sid"]) == "val" for i in ev])
    _, _, res = score({k: p[val] for k, p in table.items()}, [rows[i] for i in ev[val]])
    report(res)
    ref = {"method": f"{FAMILY[:-1]}_ens{len(SEEDS)}:gated", "ablation_direct": f"{FAMILY[:-1]}_ens{len(SEEDS)}:direct",
           "ablation_refined": f"{FAMILY[:-1]}_ens{len(SEEDS)}:refined", "cnn_ens": f"{CNN[0].rsplit('seed', 1)[0]}ens{len(CNN)}",
           "bmc_ens": f"{BMC[0].rsplit('seed', 1)[0]}ens{len(BMC)}", "gbm": "gbm"}
    gap = {k: abs(res[k][m] - sel["val"][v][m]) for k, v in ref.items() for m in ("rmse", "rmse_major")}
    print("max |dryrun - selection| =", round(max(gap.values()), 4))
    if max(gap.values()) > 0.02:
        raise SystemExit(f"dry run does not reproduce the selection record: {gap}")
    xai.main(f"{FAMILY}seed{SEEDS[0]}", 4, 20.0, split="val", tag="dryrun_")


def run():
    rec = verify()
    if OUT.exists():
        raise SystemExit("primary test already opened; results in " + str(OUT))
    sel = selection()
    opened = datetime.now(timezone.utc).isoformat(timespec="seconds")
    X, rows = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
    table = predict(X, sel)
    y, sid, res = score(table, rows)
    keys = np.array([C.key(r) for r in rows])
    np.savez_compressed(C.RES / "test_primary_predictions.npz", keys=keys, y=y, sid=sid, **table)
    fx = xai.main(f"{FAMILY}seed{SEEDS[0]}", 100, 20.0, split="test")
    out = dict(opened_at=opened, lock_locked_at=rec["locked_at"], n=int(len(y)), n_storms=int(len(set(sid))),
               selected=sel["selected"], gate=sel["gate"], results=res, xai_test=fx)
    OUT.write_text(json.dumps(out, indent=1))
    st = json.loads((C.STUDY / "study.json").read_text())
    st["protected_sets_opened"].append(dict(set="test-primary HURSAT 2009-2015", opened_at=opened, by="freeze_and_test.py run",
                                            lock=str(LOCK.relative_to(C.STUDY))))
    (C.STUDY / "study.json").write_text(json.dumps(st, indent=2) + "\n")
    report(res)


if __name__ == "__main__":
    {"lock": lock, "dryrun": dryrun, "run": run}[sys.argv[1]]()

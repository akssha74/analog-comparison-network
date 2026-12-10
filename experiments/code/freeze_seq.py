"""Lock the frozen sequence analog method and its comparators, then score them once on the primary test seasons.

  freeze_seq.py dryrun   the test pipeline on development blend and val storms; must reproduce the selection record
  freeze_seq.py lock     hashes research/preregistration-seq.md, all code, models, reference banks and the selection
                         record into research/preregistration-seq.lock.json
  freeze_seq.py run      verifies every hash, refuses to run twice, scores every registered model on HURSAT 2009-2015,
                         runs the explanation check on test storms and records the opening in study.json

The primary test seasons were opened once before, for the single-image method (freeze_and_test.py,
experiments/results/test_primary.json). This script is the second and last use, for the sequence method.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import torch

import common as C
import eval_dev as E
import freeze_and_test as F1
import gate as G
import nets as N
import refine_dev as R
import select_trend as ST
import analog_t as AT
import train_analog_seq as TAS
import train_cnn_seq as S
import xai_seq

FAMILY, SEEDS = "aseq_", (0, 1, 2)
SEQ = ("cnnseq_seed0", "cnnseq_seed1", "cnnseq_seed2")
SEQ_BMC = ("cnnseq_bmc_seed0", "cnnseq_bmc_seed1", "cnnseq_bmc_seed2")
PREREG = C.STUDY / "research/preregistration-seq.md"
LOCK = C.STUDY / "research/preregistration-seq.lock.json"
OUT = C.RES / "test_primary_seq.json"
TAG = f"{FAMILY}ens{len(SEEDS)}"
SEL_KEYS = {"method": f"{TAG}:smooth_gated", "ablation_gated": f"{TAG}:gated", "ablation_refined": f"{TAG}:refined:smooth",
            "ablation_direct": f"{TAG}:direct:smooth", "ablation_single_image": "analog_v3_ens3:gated:smooth",
            "seq_ens": "cnnseq_ens3:smooth", "seq_ens_raw": "cnnseq_ens3", "seqbmc_ens": "cnnseq_bmc_ens3:smooth",
            "seqbmc_ens_raw": "cnnseq_bmc_ens3", "cnn_ens": "cnn_e18_ens3:smooth", "bmc_ens": "cnn_bmc_e18_ens3:smooth"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def locked_files():
    code = sorted((C.STUDY / "experiments/code").glob("*.py"))
    models = [C.MODELS / f"{FAMILY}seed{s}.pt" for s in SEEDS] + [C.MODELS / f"{m}.pt" for m in SEQ + SEQ_BMC]
    banks = [C.RES / f"bank_emb_{FAMILY}seed{s}.npy" for s in SEEDS]
    return [PREREG, C.STUDY / "research/brief.md"] + code + models + banks + [C.RES / f"select_{TAG}.json"] + F1.locked_files()[2:]


def lock():
    files = sorted(set(locked_files()))
    rec = dict(locked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               files={str(p.relative_to(C.STUDY)): sha(p) for p in files})
    LOCK.write_text(json.dumps(rec, indent=1))
    print("locked", len(files), "files")


def verify():
    rec = json.loads(LOCK.read_text())
    bad = [f for f, h in rec["files"].items() if sha(C.STUDY / f) != h]
    missing = [str(p.relative_to(C.STUDY)) for p in set(locked_files()) if str(p.relative_to(C.STUDY)) not in rec["files"]]
    if bad or missing:
        raise SystemExit(f"lock mismatch: changed {bad}, unlocked {missing}")
    return rec


def selection():
    return json.loads((C.RES / f"select_{TAG}.json").read_text())


def seq_preds(names, X, fidx, dev):
    out = []
    for n in names:
        m = N.CNN(in_ch=2 + 2 * len(S.LAGS)).to(dev)
        m.load_state_dict(torch.load(C.MODELS / f"{n}.pt", map_location=dev, weights_only=False)["state_dict"])
        out.append(S.predict_tta(m, X, np.arange(len(X)), fidx, C.CENTRE["hursat"], dev).astype(np.float64))
        print("predicted", n, flush=True)
    return out


def predict(X, rows, sel):
    """Estimates of every registered model for images X with row dicts rows; earlier frames and histories are taken
    within rows."""
    W, K, T, g = sel["selected"]["W"], sel["selected"]["K"], sel["selected"]["T"], np.array(sel["gate"])
    so = sel["single_image_order"]
    hs = sel["history"]
    dev = N.device()
    fidx = S.frame_index(rows)
    drows = C.hursat_meta(C.DEV_YEARS)
    drole = np.array([C.storm_role(r["sid"]) for r in drows])
    bank_y = np.array([r["wind"] for r in drows], np.float64)[drole == "train"]
    loaded = [TAS.load(f"{FAMILY}seed{s}") for s in SEEDS]
    direct, embs = [], []
    for s, (m, _, _) in zip(SEEDS, loaded):
        md = TAS.SeqAnalogNet(scale=m.scale).to(dev)
        md.load_state_dict(m.state_dict())
        p, e = TAS.predict_tta(md.cnn, X, np.arange(len(X)), fidx, C.CENTRE["hursat"], dev)
        direct.append(p.astype(np.float64))
        embs.append(e.astype(np.float16).astype(np.float32))
        print("predicted", f"{FAMILY}seed{s}", flush=True)
    y0 = np.mean(direct, 0)

    def refine(W, K, T):
        return np.mean([R.refine_path(m, e, y0, be, bank_y, W, K, T, "mean", sym=False)[-1] for (m, _, be), e in zip(loaded, embs)], 0)

    r = refine(W, K, T)
    r_single = r if (so["W"], so["K"], so["T"]) == (W, K, T) else refine(so["W"], so["K"], so["T"])
    q, rr, lag = ST.history(np.array([C.key(x) for x in rows]))
    zero = np.zeros(len(q))

    def hist(p, name):
        H, tau = hs[name]["H"], hs[name]["tau"]
        k = lag <= H
        return AT.carry_forward(p, q[k], rr[k], zero[k], len(p), lag[k], tau)

    sy0, sr = hist(y0, SEL_KEYS["method"]), hist(r, SEL_KEYS["method"])
    single = F1.predict(X, F1.selection())
    seq = np.mean(seq_preds(SEQ, X, fidx, dev), 0)
    seqb = np.mean(seq_preds(SEQ_BMC, X, fidx, dev), 0)
    table = {"method": G.apply(g, sy0, sr), "ablation_gated": G.apply(np.array(so["gate"]), y0, r_single),
             "ablation_refined": sr, "ablation_direct": sy0,
             "ablation_single_image": hist(single["method"], SEL_KEYS["ablation_single_image"]),
             "seq_ens": hist(seq, SEL_KEYS["seq_ens"]), "seq_ens_raw": seq,
             "seqbmc_ens": hist(seqb, SEL_KEYS["seqbmc_ens"]), "seqbmc_ens_raw": seqb,
             "cnn_ens": hist(single["cnn_ens"], SEL_KEYS["cnn_ens"]), "bmc_ens": hist(single["bmc_ens"], SEL_KEYS["bmc_ens"])}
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


def dryrun():
    sel = selection()
    X, rows = C.load_hursat(C.DEV_YEARS)
    ev = np.flatnonzero([C.storm_role(r["sid"]) != "train" for r in rows])
    erows = [rows[i] for i in ev]
    table = predict(X[ev], erows, sel)
    val = np.array([C.storm_role(r["sid"]) == "val" for r in erows])
    _, _, res = score({k: p[val] for k, p in table.items()}, [r for r, v in zip(erows, val) if v])
    F1.report(res)
    gap = {k: abs(res[k][m] - sel["val"][v][m]) for k, v in SEL_KEYS.items() for m in ("rmse", "rmse_major")}
    print("max |dryrun - selection| =", round(max(gap.values()), 4))
    if max(gap.values()) > 0.02:
        raise SystemExit(f"dry run does not reproduce the selection record: {gap}")
    xai_seq.main(f"{FAMILY}seed{SEEDS[0]}", 4, 20.0, split="val", tag="dryrun_")


def run():
    rec = verify()
    if OUT.exists():
        raise SystemExit("sequence test already run; results in " + str(OUT))
    sel = selection()
    opened = datetime.now(timezone.utc).isoformat(timespec="seconds")
    X, rows = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
    table = predict(X, rows, sel)
    y, sid, res = score(table, rows)
    np.savez_compressed(C.RES / "test_primary_seq_predictions.npz", keys=np.array([C.key(r) for r in rows]), y=y, sid=sid, **table)
    fx = xai_seq.main(f"{FAMILY}seed{SEEDS[0]}", 100, 20.0, split="test")
    out = dict(opened_at=opened, lock_locked_at=rec["locked_at"], n=int(len(y)), n_storms=int(len(set(sid))),
               selected=sel["selected"], gate=sel["gate"], history=sel["history"], results=res, xai_test=fx)
    OUT.write_text(json.dumps(out, indent=1))
    st = json.loads((C.STUDY / "study.json").read_text())
    st["protected_sets_opened"].append(dict(set="test-primary HURSAT 2009-2015 (second use: sequence method)", opened_at=opened,
                                            by="freeze_seq.py run", lock=str(LOCK.relative_to(C.STUDY))))
    (C.STUDY / "study.json").write_text(json.dumps(st, indent=2) + "\n")
    F1.report(res)


if __name__ == "__main__":
    {"lock": lock, "dryrun": dryrun, "run": run}[sys.argv[1]]()

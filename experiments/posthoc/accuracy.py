"""Post-hoc accuracy measures of the saved test predictions, fixed on 2026-10-13 before any of them was computed.

Descriptive only: no model is trained, selected or re-run. The script reads the saved test predictions of every model
(experiments/results/test_primary_seq_predictions.npz, all with their history stages as in the paper) and writes
experiments/results/posthoc_accuracy.json. Every measure below is reported for every model, whichever model it favours.

within10   share of images whose estimate is within 10 kt of the best-track label (all images; label >= 96 kt)
over20     share of images whose estimate misses the label by more than 20 kt (all images; label >= 96 kt)
band_acc   share of images whose estimate falls in the label's band (< 64, 64-95, >= 96 kt)
detect     images with label >= 96 kt against estimates >= 96 kt: recall (hit rate), precision and F1

Each model is compared with the method (method minus model, in percentage points for shares and in points of 100 for
recall, precision and F1) with a 95 % storm-cluster bootstrap interval: 2,000 multinomial resamples of test storms,
seed 0, as in experiments/code/eval_dev.bootstrap_diff.
"""
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "experiments/code"))
import common as C  # noqa: E402

MODELS = ("method", "seq_ens", "seqbmc_ens", "cnn_ens", "bmc_ens", "ablation_direct", "ablation_refined",
          "ablation_gated", "ablation_single_image", "seq_ens_raw", "seqbmc_ens_raw")
MAJOR = 96.0
N_BOOT, SEED = 2000, 0


def band(v):
    return np.digitize(v, [64.0, MAJOR])


def storm_counts(y, p, sid_idx, n_storms):
    """Per-storm numerators and denominators of every measure."""
    e, maj = np.abs(p - y), y >= MAJOR
    tp, fn, fp = maj & (p >= MAJOR), maj & (p < MAJOR), ~maj & (p >= MAJOR)
    cols = dict(n=np.ones_like(y), n_maj=maj, w10=e <= 10, w10_maj=(e <= 10) & maj, o20=e > 20, o20_maj=(e > 20) & maj,
                band=band(p) == band(y), tp=tp, fn=fn, fp=fp)
    return {k: np.bincount(sid_idx, weights=v.astype(float), minlength=n_storms) for k, v in cols.items()}


def measures(c):
    """Measures in percent from (possibly bootstrap-weighted) counts; c values are arrays or scalars."""
    return dict(within10=100 * c["w10"] / c["n"], within10_major=100 * c["w10_maj"] / c["n_maj"],
                over20=100 * c["o20"] / c["n"], over20_major=100 * c["o20_maj"] / c["n_maj"],
                band_acc=100 * c["band"] / c["n"], recall=100 * c["tp"] / (c["tp"] + c["fn"]),
                precision=100 * c["tp"] / (c["tp"] + c["fp"]), f1=100 * 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]))


def main():
    z = np.load(C.RES / "test_primary_seq_predictions.npz", allow_pickle=True)
    y = z["y"].astype(np.float64)
    u, sid_idx = np.unique(z["sid"], return_inverse=True)
    counts = {m: storm_counts(y, z[m].astype(np.float64), sid_idx, len(u)) for m in MODELS}
    w = np.random.default_rng(SEED).multinomial(len(u), np.full(len(u), 1 / len(u)), N_BOOT)
    boot = {m: measures({k: w @ v for k, v in c.items()}) for m, c in counts.items()}
    out = dict(n=int(len(y)), n_storms=int(len(u)), n_major=int((y >= MAJOR).sum()), n_boot=N_BOOT, seed=SEED, models={})
    for m, c in counts.items():
        point = measures({k: v.sum() for k, v in c.items()})
        row = {k: round(float(v), 3) for k, v in point.items()}
        if m != "method":
            ref = measures({k: v.sum() for k, v in counts["method"].items()})
            row["method_minus_this"] = {
                k: dict(diff=round(float(ref[k] - point[k]), 3),
                        lo=round(float(np.nanpercentile(boot["method"][k] - boot[m][k], 2.5)), 3),
                        hi=round(float(np.nanpercentile(boot["method"][k] - boot[m][k], 97.5)), 3))
                for k in point}
        out["models"][m] = row
    (C.RES / "posthoc_accuracy.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

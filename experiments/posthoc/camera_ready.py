"""Post-hoc descriptive checks requested in review round 1, run after the test set was opened.

No model is trained, selected or re-run on test images; the checks read the locked models, the saved test predictions
and explanation records, the development labels and IBTrACS. Writes experiments/results/posthoc_camera_ready.json.

labels  ratio of the HURSAT label to the IBTrACS v04r01 USA_WIND (1-min; North Atlantic and eastern Pacific) and
        TOKYO_WIND (10-min; western Pacific) at the same synoptic time, development seasons
bands   test images and distinct storms per band
bank    label range of the reference bank and, by band, the mean offset of the K reference labels from the direct
        estimate after targets outside that range are clipped to its ends (no jitter)
xai     label gap y_q - y_r of the explained test pairs, overall and by band
seeds   per-seed development check against the CNN ensemble, parsed from experiments/logs/select_per_seed.log
cost    multiply-accumulates of one encoder pass and of one pair-head comparison
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "experiments/code"))
import analog as A  # noqa: E402
import common as C  # noqa: E402

BANDS = {"ts": (0, 64), "h12": (64, 96), "major": (96, 1e9)}
W, K = 30.0, 128


def labels():
    rows = C.hursat_meta(C.DEV_YEARS)
    h = pd.DataFrame({"SID": [r["sid"] for r in rows], "t": [r["time"] for r in rows], "wind": [r["wind"] for r in rows]})
    h = h.drop_duplicates(["SID", "t"])
    h["t"] = pd.to_datetime(h["t"])
    ib = pd.read_csv(C.DATA / "ibtracs/ibtracs.ALL.list.v04r01.csv", skiprows=[1], low_memory=False,
                     usecols=["SID", "SEASON", "BASIN", "ISO_TIME", "USA_WIND", "TOKYO_WIND"], keep_default_na=False)
    ib = ib[ib["SEASON"].astype(int).between(C.DEV_YEARS[0], C.DEV_YEARS[-1])]
    ib["t"] = pd.to_datetime(ib["ISO_TIME"])
    ib = ib[ib["t"].dt.hour.isin([0, 6, 12, 18]) & (ib["t"].dt.minute == 0)]
    m = h.merge(ib, on=["SID", "t"])
    out = {}
    for name, basins, col in (("us", ("NA", "EP"), "USA_WIND"), ("tokyo", ("WP",), "TOKYO_WIND")):
        s = m[m["BASIN"].isin(basins)]
        ref = pd.to_numeric(s[col], errors="coerce")
        ok = ref >= 25
        ratio = (s["wind"][ok] / ref[ok]).to_numpy()
        out[name] = dict(basins=list(basins), column=col, n=int(ok.sum()), median_ratio=float(np.median(ratio)),
                         share_within_0p01_of_0p88=float(np.mean(np.abs(ratio - 0.88) <= 0.01)))
    return out


def bands(y, sid):
    return {b: dict(images=int(((y >= lo) & (y < hi)).sum()), storms=int(len(np.unique(sid[(y >= lo) & (y < hi)]))))
            for b, (lo, hi) in BANDS.items()}


def bank(y, y0):
    rows = C.hursat_meta(C.DEV_YEARS)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    sy = np.sort(np.array([r["wind"] for r in rows], np.float64)[role == "train"])
    tgt = y0[:, None] + np.linspace(-W, W, K)[None, :]
    j = np.clip(np.searchsorted(sy, tgt), 0, len(sy) - 1)
    off = sy[j].mean(1) - y0
    return dict(min_label=float(sy[0]), max_label=float(sy[-1]), n=int(len(sy)),
                share_test_windows_below_min=float((y0 - W < sy[0]).mean()),
                share_test_windows_above_max=float((y0 + W > sy[-1]).mean()),
                mean_ref_offset={b: float(off[(y >= lo) & (y < hi)].mean()) for b, (lo, hi) in BANDS.items()})


def xai():
    z = np.load(C.RES / "xai_analog_v3_seed0_test_examples.npz")
    gap, d, yq = z["y_q"].astype(np.float64) - z["y_r"], z["d"].astype(np.float64), z["y_q"]
    by = {b: dict(gap=float(gap[(yq >= lo) & (yq < hi)].mean()), D=float(d[(yq >= lo) & (yq < hi)].mean()))
          for b, (lo, hi) in BANDS.items()}
    return dict(n=int(len(gap)), mean_gap=float(gap.mean()), mean_D=float(d.mean()), by_band=by)


def seeds():
    text = (STUDY / "experiments/logs/select_per_seed.log").read_text()
    out = {}
    for s, block in re.findall(r"== seed (\d+)\n(.*?)(?=\n== seed|\Z)", text, re.S):
        line = next(ln for ln in block.splitlines() if ln.startswith("cnn_e18_ens3"))
        a, alo, ahi, mj, mlo, mhi = map(float, re.search(
            r"all ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] major ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", line).groups())
        out[s] = dict(all=a, all_ci=[alo, ahi], major=mj, major_ci=[mlo, mhi])
    return out


def cost():
    m = A.AnalogNet().eval()
    x, e = torch.zeros(1, 2, 128, 128), torch.zeros(1, 512)
    with torch.no_grad():
        with FlopCounterMode(display=False) as f:
            m.embed(x)
        enc = f.get_total_flops() / 2
        with FlopCounterMode(display=False) as f:
            m.diff(e, e)
        pair = f.get_total_flops() / 2
    n_net, n_rot = 3, 8
    return dict(encoder_macs=enc, pair_macs=pair, cnn_ensemble_macs=n_net * n_rot * enc,
                refinement_macs=n_net * K * pair, refinement_over_encoders=n_net * K * pair / (n_net * n_rot * enc))


def main():
    z = np.load(C.RES / "test_primary_predictions.npz", allow_pickle=True)
    y, sid, y0 = z["y"].astype(np.float64), z["sid"], z["ablation_direct"].astype(np.float64)
    out = dict(labels=labels(), bands=bands(y, sid), bank=bank(y, y0), xai=xai(), seeds=seeds(), cost=cost())
    (C.RES / "posthoc_camera_ready.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

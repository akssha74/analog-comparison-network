"""Post-hoc descriptive facts for the sequence-method paper, computed after the second test run.

No model is trained, selected or re-run on test images; the script reads test metadata (times, satellites, labels),
the saved explanation records, the development selection log and the locked network definition. Writes
experiments/results/posthoc_seq.json.

frames   share of test images whose storm has an image 6, 12 and 24 h earlier (all bands and >= 96 kt); test images
         that share their storm and time with another image (several satellites)
history  mean number of images averaged per estimate by the history stage of the method (H = 6 h)
xai      label gap y_q - y_r and predicted difference D of the explained test pairs, by band; whether the current
         images of query and reference have no missing pixels in the disk (display rule of fig-xai)
seeds    per-seed development check against the sequence CNN ensemble, parsed from experiments/logs/select_seq_per_seed.log
cost     multiply-accumulates of one sequence-encoder pass and of the refinement (3 networks, K references, T steps);
         wall time of the 24 encoder passes per image (batch 256) and training seconds per network from the logs,
         both on a shared machine
training training squared error of the sequence CNN and sequence Balanced-MSE CNN at the last epoch, and its change
         over the last four epochs, from the training logs
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "experiments/code"))
import common as C  # noqa: E402
import nets as N  # noqa: E402
import select_trend as ST  # noqa: E402
import train_analog_seq as TAS  # noqa: E402
import train_cnn_seq as S  # noqa: E402

BANDS = {"ts": (0, 64), "h12": (64, 96), "major": (96, 1e9)}


def frames(rows):
    y = np.array([r["wind"] for r in rows])
    ok = S.frame_index(rows) >= 0
    out = {}
    for name, m in (("all", np.ones(len(y), bool)), ("major", y >= 96)):
        out[name] = dict(n=int(m.sum()), share_by_lag={str(L): float(ok[m, k].mean()) for k, L in enumerate(S.LAGS)},
                         share_all_lags=float(ok[m].all(1).mean()), share_no_lag=float((~ok[m]).all(1).mean()))
    fix = [(r["sid"], r["time"]) for r in rows]
    _, inv, cnt = np.unique(np.array(fix, dtype=object).astype(str), axis=0, return_inverse=True, return_counts=True)
    out["fixes"] = dict(n=int(len(cnt)), images_sharing_fix=int((cnt[inv.ravel()] > 1).sum()))
    return out


def history(rows, H):
    q, _, lag = ST.history(np.array([C.key(r) for r in rows]))
    n = np.bincount(q[lag <= H], minlength=len(rows))
    return dict(H=H, mean_images=float(n.mean()), share_single=float((n == 1).mean()))


def xai():
    z = np.load(C.RES / "xai_seq_aseq_seed0_test_examples.npz")
    gap, d, yq = z["y_q"].astype(np.float64) - z["y_r"], z["d"].astype(np.float64), z["y_q"]
    by = {b: dict(gap=float(gap[(yq >= lo) & (yq < hi)].mean()), D=float(d[(yq >= lo) & (yq < hi)].mean()))
          for b, (lo, hi) in BANDS.items()}
    yy, xx = np.mgrid[:128, :128]
    disk = (yy - C.CENTRE["hursat"]) ** 2 + (xx - C.CENTRE["hursat"]) ** 2 <= N.DISK_R ** 2
    Xq, _ = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
    ok_q = [bool(np.isfinite(Xq[i][disk]).all()) for i in z["q_idx"]]
    del Xq
    Xd, _ = C.load_hursat(C.DEV_YEARS)
    ok_r = [bool(np.isfinite(Xd[i][disk]).all()) for i in z["r_idx"]]
    del Xd
    fq = S.frame_index(C.hursat_meta(C.TEST_YEARS, allow_protected={"test-primary"}))[z["q_idx"]] >= 0
    fr = S.frame_index(C.hursat_meta(C.DEV_YEARS))[z["r_idx"]] >= 0
    full = fq.all(1) & fr.all(1)
    frames = z["frames"].astype(np.float64)
    seq = {}
    for b, (lo, hi) in BANDS.items():
        m = (yq >= lo) & (yq < hi)
        seq[b] = dict(n=int(m.sum()), query_missing_any=float((~fq[m]).any(1).mean()),
                      reference_missing_any=float((~fr[m]).any(1).mean()),
                      reference_missing_by_lag={str(L): float((~fr[m, k]).mean()) for k, L in enumerate(S.LAGS)},
                      n_full=int((m & full).sum()),
                      frame_share_full=(frames[m & full].mean(0) / d[m & full].mean()).round(3).tolist())
    return dict(n=int(len(gap)), mean_gap=float(gap.mean()), mean_D=float(d.mean()), by_band=by,
                complete_current_pair=[a and b for a, b in zip(ok_q, ok_r)], sequences=seq,
                frame_share_full=(frames[full].mean(0) / d[full].mean()).round(3).tolist(), n_full=int(full.sum()))


def seeds():
    text = (STUDY / "experiments/logs/select_seq_per_seed.log").read_text()
    out = {}
    for s, block in re.findall(r"=== seed (\d+)\n(.*?)(?=\n=== seed|\Z)", text, re.S):
        line = next(ln for ln in block.splitlines() if ln.startswith("cnnseq_ens3:smooth"))
        a, alo, ahi, mj, mlo, mhi = map(float, re.search(
            r"all ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] major ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", line).groups())
        out[s] = dict(all=a, all_ci=[alo, ahi], major=mj, major_ci=[mlo, mhi])
    return out


def cost(K, T):
    m = TAS.SeqAnalogNet().eval()
    x, e = torch.zeros(1, 2 + 2 * len(S.LAGS), 128, 128), torch.zeros(1, 512)
    with torch.no_grad():
        with FlopCounterMode(display=False) as f:
            m.embed(x)
        enc = f.get_total_flops() / 2
        with FlopCounterMode(display=False) as f:
            m.diff(e, e)
        pair = f.get_total_flops() / 2
    n_net, n_rot = 3, 8
    dev, batch = N.device(), 256
    m = m.to(dev)
    xb = torch.zeros(batch, 2 + 2 * len(S.LAGS), 128, 128, device=dev)
    with torch.no_grad():
        for _ in range(3):
            m.embed(xb)
        torch.mps.synchronize() if dev.type == "mps" else None
        t0 = time.perf_counter()
        for _ in range(n_net * n_rot):
            m.embed(xb)
        torch.mps.synchronize() if dev.type == "mps" else None
        ms = 1000 * (time.perf_counter() - t0) / batch
    train = {fam: [_epochs(STUDY / f"experiments/logs/{fam}_seed{s}.log")[-1]["sec"] for s in (0, 1, 2)]
             for fam in ("aseq", "cnnseq")}
    return dict(encoder_macs=enc, pair_macs=pair, ensemble_macs=n_net * n_rot * enc, refinement_macs=n_net * K * T * pair,
                refinement_over_encoders=n_net * K * T * pair / (n_net * n_rot * enc),
                device=str(dev), ensemble_encoder_ms_per_image=ms, batch=batch, training=train)


def _epochs(path):
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.startswith('{"epoch"')]


def training():
    """Training squared error of the sequence comparators: last epoch, and change over the last four epochs."""
    out = {}
    for fam in ("cnnseq", "cnnseq_bmc"):
        ep = [_epochs(STUDY / f"experiments/logs/{fam}_seed{s}.log") for s in (0, 1, 2)]
        out[fam] = dict(final_mse=[e[-1]["train_mse"] for e in ep], change_last4=[e[-1]["train_mse"] - e[-5]["train_mse"] for e in ep])
    return out


def main():
    sel = json.loads((C.RES / "select_aseq_ens3.json").read_text())["selected"]
    rows = C.hursat_meta(C.TEST_YEARS, allow_protected={"test-primary"})
    out = dict(frames=frames(rows), history=history(rows, sel["H"]), xai=xai(), seeds=seeds(), cost=cost(sel["K"], sel["T"]),
               training=training())
    (C.RES / "posthoc_seq.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

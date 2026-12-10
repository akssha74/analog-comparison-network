"""Sequence-input CNN comparator: the image CNN with the same storm's images 6, 12 and 24 h earlier as extra channels.

The earlier frame at lag k is the image of the same storm at exactly t - k h, from the same satellite when there is
one; a missing frame is zero with zero validity. All frames share one random rotation about the storm centre.
Training is the 18-epoch CNN's (batch 256, AdamW, cosine schedule), with MSE or Balanced MSE (train_cnn.bmc_loss,
learned noise scale starting at 8 kt).

Usage: train_cnn_seq.py <seed> [--epochs E] [--tag T] [--loss mse|bmc]
Writes data/models/cnnseq_<tag>seed<k>.pt and experiments/results/dev_cnnseq_<tag>seed<k>.npz.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import analog_t as AT
import common as C
import nets as N
import train_cnn as TC

LAGS = (6, 12, 24)
CONFIG = dict(arch="resnet18-8ch", lags=list(LAGS), batch=256, lr=1e-3, weight_decay=1e-4, epochs=18, schedule="cosine",
              loss="mse", rotation_aug=True, tta_rotations=8)


def frame_index(rows, lags=LAGS):
    """(N, len(lags)) row index of each earlier frame, -1 where the storm has no image at that time."""
    sid = [r["sid"] for r in rows]
    hrs = AT.hours([r["time"] for r in rows])
    at = {}
    for i, (s, h, r) in enumerate(zip(sid, hrs, rows)):
        at.setdefault((s, int(h)), []).append(i)
    out = np.full((len(rows), len(lags)), -1, np.int64)
    for i, (s, h, r) in enumerate(zip(sid, hrs, rows)):
        for k, L in enumerate(lags):
            c = at.get((s, int(h) - L))
            if c:
                same = [j for j in c if rows[j]["sat"] == r["sat"]]
                out[i, k] = (same or c)[0]
    return out


def stack(X, idx, fidx, centre):
    """(B, 2 + 2 len(lags), 128, 128) input for rows idx."""
    parts = [N.prep(X[idx], centre)]
    for k in range(fidx.shape[1]):
        j = fidx[idx, k]
        f = torch.zeros(len(idx), 2, X.shape[1], X.shape[2])
        ok = j >= 0
        if ok.any():
            f[torch.from_numpy(ok)] = N.prep(X[j[ok]], centre)
        parts.append(f)
    return torch.cat(parts, 1)


@torch.no_grad()
def predict_tta(model, X, idx, fidx, centre, dev, n_rot=8, batch=256):
    model.eval()
    out = np.empty(len(idx), np.float32)
    for a in range(0, len(idx), batch):
        xb = stack(X, idx[a:a + batch], fidx, centre).to(dev)
        ps = []
        for k in range(n_rot):
            ang = torch.full((len(xb),), 2 * math.pi * k / n_rot, device=dev)
            ps.append(model(N.rotate(xb, ang, centre) if k else xb)[0])
        out[a:a + batch] = torch.stack(ps).mean(0).cpu().numpy()
    return out


def main(seed, epochs=None, tag="", loss="mse"):
    cfg = dict(CONFIG, seed=seed, loss=loss)
    if epochs is not None:
        cfg["epochs"] = epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = N.device()
    X, rows = C.load_hursat(C.DEV_YEARS)
    fidx = frame_index(rows)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    centre = C.CENTRE["hursat"]
    tr = np.flatnonzero(role == "train")
    model = N.CNN(in_ch=2 + 2 * len(LAGS)).to(dev)
    params = [{"params": model.parameters()}]
    if loss == "bmc":
        sigma = torch.nn.Parameter(torch.tensor(8.0, device=dev))
        params.append({"params": [sigma], "weight_decay": 0.0})
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(tr) // cfg["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * steps)
    log, t0 = [], time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for s in range(steps):
            b = np.sort(perm[s * cfg["batch"]:(s + 1) * cfg["batch"]])
            xb = stack(X, b, fidx, centre).to(dev)
            ang = torch.from_numpy(rng.uniform(0, 2 * math.pi, len(b)).astype(np.float32)).to(dev)
            pred, _ = model(N.rotate(xb, ang, centre))
            yb = torch.from_numpy(y[b]).to(dev)
            obj = TC.bmc_loss(pred, yb, sigma) if loss == "bmc" else F.mse_loss(pred, yb)
            opt.zero_grad()
            obj.backward()
            opt.step()
            sched.step()
            tot += float(F.mse_loss(pred.detach(), yb))
        log.append(dict(epoch=ep, train_mse=tot / steps, sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
    name = f"cnnseq_{tag}seed{seed}"
    torch.save(dict(state_dict=model.state_dict(), config=cfg, log=log), C.MODELS / f"{name}.pt")
    ev = np.flatnonzero(role != "train")
    p = predict_tta(model, X, ev, fidx, centre, dev, cfg["tta_rotations"])
    keys = np.array([C.key(rows[i]) for i in ev])
    np.savez_compressed(C.RES / f"dev_{name}.npz", keys=keys, pred=p, role=role[ev], y=y[ev],
                        frames=(fidx[ev] >= 0).sum(1).astype(np.int8))
    for rl in ("blend", "val"):
        m = role[ev] == rl
        print(rl, json.dumps({k: round(v, 3) for k, v in C.metrics(y[ev][m], p[m]).items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--loss", default="mse", choices=["mse", "bmc"])
    a = ap.parse_args()
    main(a.seed, a.epochs, a.tag, a.loss)

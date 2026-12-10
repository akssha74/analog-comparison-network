"""IC4'27 camera-ready (reviewer concern 3), post-hoc: sequence CNN trained with weighted MSE.

Same network, input, rotation augmentation, batch, optimiser, schedule and 18 epochs as the sequence CNN (CNN-S,
train_cnn_seq.py), but every training image's squared error is weighted by the rare-intensity weight that ACN-S uses
to draw its pair queries: w_i proportional to p(y_i)^-1/2, with p the share of training images in the image's 5-kt bin
(analog.tempered_weights, beta = 0.5), scaled to mean one over the training images. Per batch the loss is
sum_b w_b (pred_b - y_b)^2 / sum_b w_b. The comparator thus gets ACN-S's reweighting without its comparison.

Not part of the registered protocol; added after the IC4'27 reviews and labelled post-hoc. train_cnn_seq.py is
locked (research/preregistration-seq.lock.json) and is imported, not modified.

Usage: train_cnn_seq_wmse.py <seed>
Writes data/models/cnnseq_wmse_seed<k>.pt and experiments/results/dev_cnnseq_wmse_seed<k>.npz.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import analog as A
import common as C
import nets as N
import train_cnn_seq as S

BETA = 0.5
CONFIG = dict(S.CONFIG, loss="wmse", beta=BETA, bin_kt=5.0)


def main(seed):
    cfg = dict(CONFIG, seed=seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = N.device()
    X, rows = C.load_hursat(C.DEV_YEARS)
    fidx = S.frame_index(rows)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    centre = C.CENTRE["hursat"]
    tr = np.flatnonzero(role == "train")
    w = np.zeros(len(rows), np.float32)
    wt = A.tempered_weights(y[tr], BETA, cfg["bin_kt"])
    w[tr] = (wt / wt.mean()).astype(np.float32)
    model = N.CNN(in_ch=2 + 2 * len(S.LAGS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(tr) // cfg["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * steps)
    log, t0 = [], time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for s in range(steps):
            b = np.sort(perm[s * cfg["batch"]:(s + 1) * cfg["batch"]])
            xb = S.stack(X, b, fidx, centre).to(dev)
            ang = torch.from_numpy(rng.uniform(0, 2 * math.pi, len(b)).astype(np.float32)).to(dev)
            pred, _ = model(N.rotate(xb, ang, centre))
            yb = torch.from_numpy(y[b]).to(dev)
            wb = torch.from_numpy(w[b]).to(dev)
            obj = (wb * (pred - yb) ** 2).sum() / wb.sum()
            opt.zero_grad()
            obj.backward()
            opt.step()
            sched.step()
            tot += float(F.mse_loss(pred.detach(), yb))
        log.append(dict(epoch=ep, train_mse=tot / steps, sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
    name = f"cnnseq_wmse_seed{seed}"
    torch.save(dict(state_dict=model.state_dict(), config=cfg, log=log), C.MODELS / f"{name}.pt")
    ev = np.flatnonzero(role != "train")
    p = S.predict_tta(model, X, ev, fidx, centre, dev, cfg["tta_rotations"])
    keys = np.array([C.key(rows[i]) for i in ev])
    np.savez_compressed(C.RES / f"dev_{name}.npz", keys=keys, pred=p, role=role[ev], y=y[ev],
                        frames=(fidx[ev] >= 0).sum(1).astype(np.int8))
    for rl in ("blend", "val"):
        m = role[ev] == rl
        print(rl, json.dumps({k: round(v, 3) for k, v in C.metrics(y[ev][m], p[m]).items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    main(ap.parse_args().seed)

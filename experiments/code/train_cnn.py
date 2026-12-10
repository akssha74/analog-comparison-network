"""Train one image-CNN member on the development train storms and predict blend and val storms.

Usage: train_cnn.py <seed> [--epochs E] [--tag T] [--loss mse|bmc]
Writes data/models/cnn_<tag>seed<k>.pt and experiments/results/dev_cnn_<tag>seed<k>.npz
(predictions and 512-d embeddings for blend + val rows, keyed by sid|time|sat).
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C
import nets as N

CONFIG = dict(arch="resnet18-2ch", batch=256, lr=1e-3, weight_decay=1e-4, epochs=12, schedule="cosine", loss="mse",
              rotation_aug=True, tta_rotations=8)


def bmc_loss(pred, y, sigma):
    """Balanced MSE, batch Monte-Carlo form (Ren et al., CVPR 2022)."""
    logits = -(pred[:, None] - y[None, :]) ** 2 / (2 * sigma ** 2)
    return F.cross_entropy(logits, torch.arange(len(y), device=y.device)) * (2 * sigma ** 2).detach()


def main(seed, epochs=None, tag="", years=None, loss="mse"):
    cfg = dict(CONFIG, seed=seed, loss=loss)
    if epochs:
        cfg["epochs"] = epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = N.device()
    X, rows = C.load_hursat(years or C.DEV_YEARS)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    centre = C.CENTRE["hursat"]
    tr = np.flatnonzero(role == "train")
    model = N.CNN().to(dev)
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
            xb = N.prep(X[b], centre).to(dev)
            ang = torch.from_numpy(rng.uniform(0, 2 * math.pi, len(b)).astype(np.float32)).to(dev)
            xb = N.rotate(xb, ang, centre)
            pred, _ = model(xb)
            yb = torch.from_numpy(y[b]).to(dev)
            obj = bmc_loss(pred, yb, sigma) if loss == "bmc" else F.mse_loss(pred, yb)
            opt.zero_grad()
            obj.backward()
            opt.step()
            sched.step()
            tot += float(F.mse_loss(pred.detach(), yb))
        log.append(dict(epoch=ep, train_mse=tot / steps, sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
    name = f"cnn_{tag}seed{seed}"
    C.MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), config=cfg, log=log), C.MODELS / f"{name}.pt")
    ev = np.flatnonzero(role != "train")
    p, e = N.predict_tta(model, X[ev], centre, dev, cfg["tta_rotations"])
    keys = np.array([f"{rows[i]['sid']}|{rows[i]['time']}|{rows[i]['sat']}" for i in ev])
    C.RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.RES / f"dev_{name}.npz", keys=keys, pred=p, emb=e.astype(np.float16), role=role[ev], y=y[ev])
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
    main(a.seed, a.epochs, a.tag, loss=a.loss)

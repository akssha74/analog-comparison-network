"""Train the analog comparison network on development train storms; evaluate on blend and val storms.

Usage: train_analog.py <seed> [--init cnn_seed0] [--epochs E] [--lr R] [--pair-weight L] [--beta B] [--window W] [--tag T]
--pair-weight 0 is the equal-compute control (same schedule, direct loss only).
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import analog as A
import common as C
import nets as N

CONFIG = dict(batch_direct=256, batch_pairs=64, lr=1e-3, weight_decay=1e-4, epochs=12, schedule="cosine", pair_weight=1.0,
              beta=0.5, window=30.0, pairs="sampled", max_pairs=16384, refine_K=64, refine_steps=3, tta_rotations=8)


def batch_all_pairs(yb, sb, wb, window, max_pairs, dev):
    """All cross-storm pairs (i < j) in the batch with |y_i - y_j| <= window, subsampled to max_pairs, with pair
    weights (w_i + w_j) / 2."""
    i, j = torch.triu_indices(len(yb), len(yb), 1, device=dev)
    keep = ((yb[i] - yb[j]).abs() <= window) & (sb[i] != sb[j])
    i, j = i[keep], j[keep]
    if len(i) > max_pairs:
        sel = torch.randperm(len(i), device=dev)[:max_pairs]
        i, j = i[sel], j[sel]
    return i, j, (wb[i] + wb[j]) / 2


def main(seed, init=None, tag="", **over):
    cfg = dict(CONFIG, seed=seed, init=init, **{k: v for k, v in over.items() if v is not None})
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = N.device()
    X, rows = C.load_hursat(C.DEV_YEARS)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    sid = np.array([r["sid"] for r in rows])
    centre = C.CENTRE["hursat"]
    tr = np.flatnonzero(role == "train")
    model = A.AnalogNet(scale=cfg["window"]).to(dev)
    if init:
        ck = torch.load(C.MODELS / f"{init}.pt", map_location=dev, weights_only=False)
        model.cnn.load_state_dict(ck["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(tr) // cfg["batch_direct"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * steps)
    wq = A.tempered_weights(y[tr], cfg["beta"])
    w_img = np.zeros(len(y), np.float32)
    w_img[tr] = wq / wq.mean()
    sid_code = np.unique(sid, return_inverse=True)[1]
    sampler = A.ReferenceSampler(y, sid, tr, rng)
    log, t0 = [], time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(tr)
        td = tp = 0.0
        for s in range(steps):
            b = np.sort(perm[s * cfg["batch_direct"]:(s + 1) * cfg["batch_direct"]])
            q = r = np.empty(0, int)
            if cfg["pair_weight"] > 0:
                q = rng.choice(tr, cfg["batch_pairs"], p=wq)
                r = sampler.draw(y[q] + rng.uniform(-cfg["window"], cfg["window"], len(q)), exclude_sid=sid[q])
            idx = np.concatenate([b, q, r])
            xx = N.rotate(N.prep(X[idx], centre).to(dev), A.rotation(len(idx), rng, dev), centre)
            pred, e = model.embed(xx)
            nb, nq = len(b), len(q)
            loss_d = F.mse_loss(pred[:nb], torch.from_numpy(y[b]).to(dev))
            loss = loss_d
            if nq and cfg["pairs"] == "all":
                yb = torch.from_numpy(y[idx]).to(dev)
                i, j, wp = batch_all_pairs(yb, torch.from_numpy(sid_code[idx]).to(dev), torch.from_numpy(w_img[idx]).to(dev),
                                           cfg["window"], cfg["max_pairs"], dev)
                d = model.diff(e[i], e[j])
                loss_p = (wp * (d - (yb[i] - yb[j])) ** 2).sum() / wp.sum()
                loss = loss + cfg["pair_weight"] * loss_p
                tp += float(loss_p.detach())
            elif nq:
                d = model.diff(e[nb:nb + nq], e[nb + nq:])
                loss_p = F.mse_loss(d, torch.from_numpy(y[q] - y[r]).to(dev))
                loss = loss + cfg["pair_weight"] * loss_p
                tp += float(loss_p.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            td += float(loss_d.detach())
        log.append(dict(epoch=ep, direct_mse=td / steps, pair_mse=tp / steps, sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
    name = f"analog_{tag}seed{seed}"
    torch.save(dict(state_dict=model.state_dict(), config=cfg, log=log), C.MODELS / f"{name}.pt")
    p, e = N.predict_tta(model.cnn, X, centre, dev, cfg["tta_rotations"])
    keys = np.array([C.key(r) for r in rows])
    out = dict(keys=keys, role=role, y=y, direct=p)
    if cfg["pair_weight"] > 0:
        bank = role == "train"
        for st in range(1, cfg["refine_steps"] + 1):
            est, spread = A.refine(model, e[~bank], p[~bank], e[bank], y[bank], cfg["window"], cfg["refine_K"], st,
                                   np.random.default_rng(seed), dev=dev)
            full = np.full(len(y), np.nan, np.float32)
            full[~bank] = est
            out[f"refined{st}"] = full
            if st == cfg["refine_steps"]:
                sp = np.full(len(y), np.nan, np.float32)
                sp[~bank] = spread
                out["spread"] = sp
    ev = role != "train"
    np.savez_compressed(C.RES / f"dev_{name}.npz", **{k: v[ev] for k, v in out.items()}, emb=e[ev].astype(np.float16))
    np.save(C.RES / f"bank_emb_{name}.npy", e[role == "train"].astype(np.float16))
    for rl in ("blend", "val"):
        m = role == rl
        for k in [k for k in out if k == "direct" or k.startswith("refined")]:
            print(rl, k, json.dumps({a: round(b, 3) for a, b in C.metrics(y[m], out[k][m]).items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--init")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--pair-weight", type=float)
    ap.add_argument("--beta", type=float)
    ap.add_argument("--window", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--pairs", choices=["sampled", "all"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.seed, a.init, a.tag, epochs=a.epochs, pair_weight=a.pair_weight, beta=a.beta, window=a.window, lr=a.lr,
         pairs=a.pairs)

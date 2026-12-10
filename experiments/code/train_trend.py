"""Train the analog and trend comparison network on development train storms; save blend and val outputs.

Each step passes 384 images through the encoder, as for the analog network v3 (equal budget with the 18-epoch CNN):
128 anchors from a permutation of the training images, one same-storm partner within +/- L hours for each anchor,
64 queries drawn with tempered weights and one cross-storm reference per query. Losses:
  L_d  direct head, mean squared error over the 256 anchors and partners;
  L_p  pair head, all cross-storm pairs within the window in the batch (as v3);
  L_t  trend head, the 128 anchor-partner pairs, weighted by the mean tempered weight of the two images.

Usage: train_trend.py <seed> [--trend head|shared] [--lag L] [--trend-weight w] [--tag T]
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import analog as A
import analog_t as AT
import common as C
import nets as N
import train_analog as TA

CONFIG = dict(TA.CONFIG, pairs="all", batch_anchor=128, trend="head", lag=24.0, trend_weight=1.0)


def main(seed, tag="", **over):
    cfg = dict(CONFIG, seed=seed, **{k: v for k, v in over.items() if v is not None})
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = N.device()
    X, rows = C.load_hursat(C.DEV_YEARS)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    sid = np.array([r["sid"] for r in rows])
    hrs = AT.hours([r["time"] for r in rows])
    centre = C.CENTRE["hursat"]
    tr = np.flatnonzero(role == "train")
    indptr, nb = AT.windows(sid, hrs, -cfg["lag"], cfg["lag"], self_pair=False)
    has = np.diff(indptr) > 0
    anchors = tr[has[tr]]
    model = AT.TrendNet(scale=cfg["window"], trend=cfg["trend"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(tr) // cfg["batch_direct"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * steps)
    wq = A.tempered_weights(y[tr], cfg["beta"])
    w_img = np.zeros(len(y), np.float32)
    w_img[tr] = wq / wq.mean()
    sid_code = np.unique(sid, return_inverse=True)[1]
    sampler = A.ReferenceSampler(y, sid, tr, rng)
    log, t0 = [], time.time()
    na = cfg["batch_anchor"]
    for ep in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(anchors)
        td = tp = tt = 0.0
        for s in range(steps):
            a = perm[(s * na) % len(perm):(s * na) % len(perm) + na]
            p = nb[indptr[a] + rng.integers(0, indptr[a + 1] - indptr[a])]
            q = rng.choice(tr, cfg["batch_pairs"], p=wq)
            r = sampler.draw(y[q] + rng.uniform(-cfg["window"], cfg["window"], len(q)), exclude_sid=sid[q])
            idx = np.concatenate([a, p, q, r])
            xx = N.rotate(N.prep(X[idx], centre).to(dev), A.rotation(len(idx), rng, dev), centre)
            pred, e = model.embed(xx)
            nd = 2 * len(a)
            yb = torch.from_numpy(y[idx]).to(dev)
            loss_d = F.mse_loss(pred[:nd], yb[:nd])
            i, j, wp = TA.batch_all_pairs(yb, torch.from_numpy(sid_code[idx]).to(dev), torch.from_numpy(w_img[idx]).to(dev),
                                          cfg["window"], cfg["max_pairs"], dev)
            d = model.diff(e[i], e[j])
            loss_p = (wp * (d - (yb[i] - yb[j])) ** 2).sum() / wp.sum()
            ia, ip = torch.arange(len(a), device=dev), torch.arange(len(a), nd, device=dev)
            wt = (torch.from_numpy(w_img[idx]).to(dev)[ia] + torch.from_numpy(w_img[idx]).to(dev)[ip]) / 2
            dt = model.diff_trend(e[ia], e[ip])
            loss_t = (wt * (dt - (yb[ia] - yb[ip])) ** 2).sum() / wt.sum()
            loss = loss_d + cfg["pair_weight"] * loss_p + cfg["trend_weight"] * loss_t
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            td, tp, tt = td + float(loss_d.detach()), tp + float(loss_p.detach()), tt + float(loss_t.detach())
        log.append(dict(epoch=ep, direct_mse=td / steps, pair_mse=tp / steps, trend_mse=tt / steps, sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
    name = f"trend_{tag}seed{seed}"
    torch.save(dict(state_dict=model.state_dict(), config=cfg, log=log), C.MODELS / f"{name}.pt")
    pd, e = N.predict_tta(model.cnn, X, centre, dev, cfg["tta_rotations"])
    keys = np.array([C.key(r) for r in rows])
    ev = role != "train"
    np.savez_compressed(C.RES / f"dev_{name}.npz", keys=keys[ev], role=role[ev], y=y[ev], direct=pd[ev], emb=e[ev].astype(np.float16))
    np.save(C.RES / f"bank_emb_{name}.npy", e[role == "train"].astype(np.float16))
    model = model.cpu().eval()
    times = np.array([r["time"] for r in rows])[ev]
    qq, rr = AT.history_pairs(sid[ev], times, 24.0)
    dd = AT.trend_diffs([(model, e[ev].astype(np.float16))], qq, rr)
    lag = AT.hours(times)[qq] - AT.hours(times)[rr]
    yv, rv = y[ev].astype(np.float64), role[ev]
    for L in (3, 6, 12, 24):
        m = (rv[qq] == "val") & (lag == L)
        dy = yv[qq][m] - yv[rr][m]
        print(f"val lag {L:2d}h trend rmse {np.sqrt(np.mean((dd[m] - dy) ** 2)):.2f} |dy| rms {np.sqrt(np.mean(dy ** 2)):.2f} "
              f"slope {np.polyfit(dy, dd[m], 1)[0]:.2f}", flush=True)
    for H in (0, 6, 12, 24):
        k = AT.hours(times)[qq] - AT.hours(times)[rr] <= H
        fused = AT.carry_forward(pd[ev].astype(np.float64), qq[k], rr[k], dd[k], len(yv))
        for rl in ("blend", "val"):
            m = rv == rl
            print(rl, f"direct+trend H{H}", json.dumps({a: round(b, 3) for a, b in C.metrics(yv[m], fused[m]).items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--trend", choices=["head", "shared"])
    ap.add_argument("--lag", type=float)
    ap.add_argument("--trend-weight", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.seed, a.tag, trend=a.trend, lag=a.lag, trend_weight=a.trend_weight, epochs=a.epochs)

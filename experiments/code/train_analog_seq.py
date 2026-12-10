"""Analog comparison network on image sequences: the v3 network and training with the sequence input of
train_cnn_seq.py (the current image and the same storm's images 6, 12 and 24 h earlier as extra channels).

Queries and references are both short sequences, so the pair head compares the recent evolution of two storms as
well as their current images. Each step passes 384 sequences (256 uniform, 64 tempered queries, 64 cross-storm
references), so the budget equals the 18-epoch sequence CNN.

Usage: train_analog_seq.py <seed> [--epochs E] [--tag T]
Writes data/models/aseq_<tag>seed<k>.pt, experiments/results/dev_aseq_<tag>seed<k>.npz and the bank embeddings.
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
import train_analog as TA
import train_cnn_seq as S

CONFIG = dict(TA.CONFIG, pairs="all", lags=list(S.LAGS))


class SeqAnalogNet(A.AnalogNet):
    def __init__(self, scale=30.0, hidden=256, n_lags=len(S.LAGS)):
        super().__init__(scale, hidden)
        self.cnn = N.CNN(in_ch=2 + 2 * n_lags)


@torch.no_grad()
def predict_tta(cnn, X, idx, fidx, centre, dev, n_rot=8, batch=256):
    """Direct estimates and 512-d embeddings averaged over n_rot rotations, for rows idx."""
    cnn.eval()
    out, emb = np.empty(len(idx), np.float32), np.empty((len(idx), 512), np.float32)
    for a in range(0, len(idx), batch):
        xb = S.stack(X, idx[a:a + batch], fidx, centre).to(dev)
        ps, es = [], []
        for k in range(n_rot):
            ang = torch.full((len(xb),), 2 * math.pi * k / n_rot, device=dev)
            p, e = cnn(N.rotate(xb, ang, centre) if k else xb)
            ps.append(p)
            es.append(e)
        out[a:a + batch] = torch.stack(ps).mean(0).cpu().numpy()
        emb[a:a + batch] = torch.stack(es).mean(0).cpu().numpy()
    return out, emb


def load(name):
    ck = torch.load(C.MODELS / f"{name}.pt", map_location="cpu", weights_only=False)
    model = SeqAnalogNet(scale=ck["config"]["window"], n_lags=len(ck["config"]["lags"])).eval()
    model.load_state_dict(ck["state_dict"])
    d = np.load(C.RES / f"dev_{name}.npz")
    return model, d, np.load(C.RES / f"bank_emb_{name}.npy").astype(np.float32)


def main(seed, tag="", epochs=None):
    cfg = dict(CONFIG, seed=seed)
    if epochs is not None:
        cfg["epochs"] = epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = N.device()
    X, rows = C.load_hursat(C.DEV_YEARS)
    fidx = S.frame_index(rows)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    sid = np.array([r["sid"] for r in rows])
    centre = C.CENTRE["hursat"]
    tr = np.flatnonzero(role == "train")
    model = SeqAnalogNet(scale=cfg["window"]).to(dev)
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
            q = rng.choice(tr, cfg["batch_pairs"], p=wq)
            r = sampler.draw(y[q] + rng.uniform(-cfg["window"], cfg["window"], len(q)), exclude_sid=sid[q])
            idx = np.concatenate([b, q, r])
            xx = N.rotate(S.stack(X, idx, fidx, centre).to(dev), A.rotation(len(idx), rng, dev), centre)
            pred, e = model.embed(xx)
            yb = torch.from_numpy(y[idx]).to(dev)
            loss_d = F.mse_loss(pred[:len(b)], yb[:len(b)])
            i, j, wp = TA.batch_all_pairs(yb, torch.from_numpy(sid_code[idx]).to(dev), torch.from_numpy(w_img[idx]).to(dev),
                                          cfg["window"], cfg["max_pairs"], dev)
            loss_p = (wp * (model.diff(e[i], e[j]) - (yb[i] - yb[j])) ** 2).sum() / wp.sum()
            loss = loss_d + cfg["pair_weight"] * loss_p
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            td, tp = td + float(loss_d.detach()), tp + float(loss_p.detach())
        log.append(dict(epoch=ep, direct_mse=td / steps, pair_mse=tp / steps, sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
    name = f"aseq_{tag}seed{seed}"
    torch.save(dict(state_dict=model.state_dict(), config=cfg, log=log), C.MODELS / f"{name}.pt")
    p, e = predict_tta(model.cnn, X, np.arange(len(rows)), fidx, centre, dev, cfg["tta_rotations"])
    keys = np.array([C.key(r) for r in rows])
    ev = role != "train"
    np.savez_compressed(C.RES / f"dev_{name}.npz", keys=keys[ev], role=role[ev], y=y[ev], direct=p[ev], emb=e[ev].astype(np.float16))
    np.save(C.RES / f"bank_emb_{name}.npy", e[role == "train"].astype(np.float16))
    for rl in ("blend", "val"):
        m = role == rl
        print(rl, "direct", json.dumps({a: round(b, 3) for a, b in C.metrics(y[m], p[m]).items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.seed, a.tag, a.epochs)

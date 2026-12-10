"""Choose the analog-refinement settings on blend storms and score them once on val storms.

Uses the saved TTA embeddings (blend/val queries and the training-storm reference bank) and the trained pair head.
Grid: window W, number of references K, refinement steps T and aggregator. The selection criterion is overall
blend RMSE; ties within 0.01 kt go to the smaller T.

Usage: refine_dev.py <model-name> [<model-name> ...]   (several names: seed ensemble of refined estimates)
Writes experiments/results/refine_<first-name>.json.
"""
import itertools
import json
import sys

import numpy as np
import torch

import analog as A
import common as C

GRID = dict(W=[10.0, 15.0, 20.0, 30.0, 40.0], K=[32, 64, 128], T=[1, 2, 3, 4, 6], agg=["mean", "median"])


@torch.no_grad()
def refine_path(model, eq, y0, bank_e, bank_y, W, K, T, agg, sym=True, w_min=2.5, seed=0, batch=512):
    """Estimates after each of 1..T steps (T, N). With sym, the reference window is narrowed near the ends of the
    label range so that it stays symmetric about the current estimate."""
    rng = np.random.default_rng(seed)
    order = np.argsort(bank_y)
    sy, se = bank_y[order], torch.from_numpy(bank_e[order])
    unit = np.linspace(-1.0, 1.0, K)
    est = np.asarray(y0, np.float64).copy()
    path = []
    for _ in range(T):
        new = np.empty_like(est)
        for a in range(0, len(est), batch):
            q = torch.from_numpy(eq[a:a + batch])
            e = est[a:a + batch, None]
            half = np.clip(np.minimum(e - sy[0], sy[-1] - e), w_min, W) if sym else np.full_like(e, W)
            tgt = e + half * unit[None, :]
            j = np.clip(np.searchsorted(sy, tgt + rng.uniform(-1.0, 1.0, tgt.shape)), 0, len(sy) - 1)
            r = se[torch.from_numpy(j.reshape(-1))]
            qq = q[:, None, :].expand(-1, K, -1).reshape(-1, q.shape[-1])
            cand = sy[j] + model.diff(qq, r).reshape(len(q), K).numpy()
            new[a:a + batch] = cand.mean(1) if agg == "mean" else np.median(cand, 1)
        est = new
        path.append(est.copy())
    return np.array(path)


def load(name):
    ck = torch.load(C.MODELS / f"{name}.pt", map_location="cpu", weights_only=False)
    model = A.AnalogNet(scale=ck["config"]["window"]).eval()
    model.load_state_dict(ck["state_dict"])
    d = np.load(C.RES / f"dev_{name}.npz")
    bank_e = np.load(C.RES / f"bank_emb_{name}.npy").astype(np.float32)
    return model, d, bank_e


def main(names):
    rows = C.hursat_meta(C.DEV_YEARS)
    role_all = np.array([C.storm_role(r["sid"]) for r in rows])
    bank_y = np.array([r["wind"] for r in rows], np.float64)[role_all == "train"]
    models = [load(n) for n in names]
    d0 = models[0][1]
    role, y = d0["role"], d0["y"].astype(np.float64)
    bl, va = role == "blend", role == "val"
    direct = np.mean([m[1]["direct"] for m in models], 0)
    results = []
    for W, K, agg in itertools.product(GRID["W"], GRID["K"], GRID["agg"]):
        paths = np.mean([refine_path(m, d["emb"].astype(np.float32), d["direct"], be, bank_y, W, K, max(GRID["T"]), agg)
                         for m, d, be in models], 0)
        for T in GRID["T"]:
            p = paths[T - 1]
            results.append(dict(W=W, K=K, T=T, agg=agg, blend_rmse=C.metrics(y[bl], p[bl])["rmse"], pred=p))
        print(W, K, agg, [round(r["blend_rmse"], 3) for r in results[-len(GRID["T"]):]], flush=True)
    best = min(results, key=lambda r: (round(r["blend_rmse"], 2), r["T"]))
    p = best["pred"]
    a = np.column_stack([np.ones(bl.sum()), direct[bl], p[bl]])
    w, *_ = np.linalg.lstsq(a, y[bl], rcond=None)
    stacked = w[0] + w[1] * direct + w[2] * p
    out = dict(models=names, grid=GRID, selected={k: best[k] for k in ("W", "K", "T", "agg")}, blend_rmse=best["blend_rmse"],
               stack_weights=w.round(4).tolist(),
               val=dict(direct=C.metrics(y[va], direct[va]), refined=C.metrics(y[va], p[va]), stacked=C.metrics(y[va], stacked[va])),
               blend=dict(direct=C.metrics(y[bl], direct[bl]), refined=C.metrics(y[bl], p[bl])))
    (C.RES / f"refine_{names[0]}{'_ens' + str(len(names)) if len(names) > 1 else ''}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(C.RES / f"refined_{names[0]}{'_ens' + str(len(names)) if len(names) > 1 else ''}.npz",
                        keys=d0["keys"], role=role, y=y, direct=direct, refined=p, stacked=stacked)
    print("selected", out["selected"], "stack", out["stack_weights"])
    for k, v in out["val"].items():
        print("val", k, {a: round(b, 3) for a, b in v.items() if not a.startswith("n")})


if __name__ == "__main__":
    main(sys.argv[1:])

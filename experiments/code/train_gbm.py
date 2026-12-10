"""Gradient-boosted trees on the azimuthal-spectral representation (development).

Usage: train_gbm.py [--seed K] [--tag T]
Fits LightGBM on train storms (early stopping on blend storms) and writes predictions for blend + val rows to
experiments/results/dev_gbm_<tag>seed<k>.npz.
"""
import argparse
import json

import lightgbm as lgb
import numpy as np

import common as C
import spectral as S

PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=127, min_data_in_leaf=40, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=12)


def dev_table():
    z = np.load(C.FEAT / "spec_hursat_dev.npz")
    rows = C.hursat_meta(C.DEV_YEARS)
    assert [C.key(r) for r in rows] == list(z["keys"])
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows], np.float32)
    return S.flat(z["F"]), y, role, z["keys"], rows


def main(seed=0, tag=""):
    Xf, y, role, keys, rows = dev_table()
    tr, bl = role == "train", role == "blend"
    params = dict(PARAMS, seed=seed)
    d_tr = lgb.Dataset(Xf[tr], y[tr], feature_name=S.flat_names())
    d_bl = lgb.Dataset(Xf[bl], y[bl], reference=d_tr)
    m = lgb.train(params, d_tr, 5000, valid_sets=[d_bl], callbacks=[lgb.early_stopping(200, verbose=False)])
    ev = ~tr
    p = m.predict(Xf[ev], num_iteration=m.best_iteration).astype(np.float32)
    name = f"gbm_{tag}seed{seed}"
    C.MODELS.mkdir(parents=True, exist_ok=True)
    m.save_model(str(C.MODELS / f"{name}.txt"), num_iteration=m.best_iteration)
    np.savez_compressed(C.RES / f"dev_{name}.npz", keys=keys[ev], pred=p, role=role[ev], y=y[ev])
    print("best_iteration", m.best_iteration)
    for rl in ("blend", "val"):
        k = role[ev] == rl
        print(rl, json.dumps({a: round(b, 3) for a, b in C.metrics(y[ev][k], p[k]).items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.seed, a.tag)

"""IC4'27 camera-ready, post-hoc analyses requested by the reviewer (paper ID 1020). Not registered; every result is
reported whatever it shows, and the paper labels all of it post-hoc.

  ic4_review.py saved    from saved test predictions and HURSAT metadata only (no network is run):
                         (3) intensity-corrected CNN-S and BMSE-S on the test seasons: the gate's piecewise-linear
                             correction fitted on blend storms after each model's history stage (as posthoc/recal_dev.py),
                             applied unchanged to the saved test predictions;
                         (1) the 1984 Objective Dvorak Technique T number that HURSAT-B1 v06 ships with every image
                             (variable odt84, "T number from the 1984 Objective Dvorak Technique"), converted to wind by
                             the Dvorak (1984) Atlantic table times 0.88 (the paper's 10-min/1-min ratio), and also
                             compared on images of 64 kt or more, where the eye-scene technique applies;
                         (5) results per basin (IBTrACS v04 BASIN at the fix, else at genesis) and per satellite.
  ic4_review.py analog   (1) a Fetanat-style analog estimator: mean label of the 10 nearest training images in a
                             rotation-invariant radial feature space of the current image and those 6, 12, 24 h earlier,
                             with its own blend-selected history stage.
  ic4_review.py wmse     (3) the weighted-MSE sequence CNN (train_cnn_seq_wmse.py) with its own blend-selected history.
  ic4_review.py spread   (5) ensemble spread of the three ACN-S networks against error on the test seasons; the
                             interval scale is fitted on blend storms.

Writes experiments/results/posthoc_ic4_<part>.json (and posthoc_ic4_<part>_predictions.npz for new estimators).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "experiments/code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy as ACC  # noqa: E402
import common as C  # noqa: E402
import eval_dev as E  # noqa: E402
import gate as G  # noqa: E402

TEST_NPZ = C.RES / "test_primary_seq_predictions.npz"
DVORAK_T = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0])
DVORAK_KT = np.array([25, 25, 30, 35, 45, 55, 65, 77, 90, 102, 115, 127, 140, 155, 170], float)
TEN_MIN = 0.88


def jdump(o):
    return json.dumps(o, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def acc_table(y, sid, preds, ref="method"):
    """Registered error metrics, storm-bootstrap RMSE differences and the accuracy measures of posthoc/accuracy.py,
    each model against ref (ref minus model)."""
    u, sid_idx = np.unique(sid, return_inverse=True)
    w = np.random.default_rng(ACC.SEED).multinomial(len(u), np.full(len(u), 1 / len(u)), ACC.N_BOOT)
    counts = {m: ACC.storm_counts(y, p, sid_idx, len(u)) for m, p in preds.items()}
    boot = {m: ACC.measures({k: w @ v for k, v in c.items()}) for m, c in counts.items()}
    out = dict(n=int(len(y)), n_storms=int(len(u)), n_major=int((y >= 96).sum()), models={})
    for m, p in preds.items():
        row = {k: round(float(v), 4) for k, v in C.metrics(y, p).items()}
        pt = ACC.measures({k: v.sum() for k, v in counts[m].items()})
        row["accuracy"] = {k: round(float(v), 3) for k, v in pt.items()}
        if m != ref:
            row["ref_minus_this"] = E.bootstrap_diff(y, preds[ref], p, sid)
            rp = ACC.measures({k: v.sum() for k, v in counts[ref].items()})
            row["ref_minus_this_accuracy"] = {
                k: dict(diff=round(float(rp[k] - pt[k]), 3),
                        lo=round(float(np.nanpercentile(boot[ref][k] - boot[m][k], 2.5)), 3),
                        hi=round(float(np.nanpercentile(boot[ref][k] - boot[m][k], 97.5)), 3)) for k in pt}
        out["models"][m] = row
    return out


def load_test():
    z = np.load(TEST_NPZ, allow_pickle=True)
    return z, z["keys"], z["y"].astype(np.float64), z["sid"]


def corrected(name_dev, p_test):
    """Gate-form additive correction fitted on blend storms (development), applied to test estimates."""
    d = np.load(C.RES / "select_aseq_ens3.npz", allow_pickle=True)
    bl = d["role"] == "blend"
    p = d[name_dev].astype(np.float64)
    a = np.linalg.lstsq(G.basis(p)[bl], (d["y"].astype(np.float64) - p)[bl], rcond=None)[0]
    return p_test + G.basis(p_test) @ a, a


def odt_lookup(years, allow=()):
    """key -> ODT T number (finite and within 1-8, else nan) from the HURSAT image tables."""
    out = {}
    for yr in years:
        for r in csv.DictReader(open(C.DER / f"images_{yr}.csv")):
            t = float(r["odt84"]) if r["odt84"] not in ("", "nan") else np.nan
            out[f"{r['sid']}|{r['time']}|{r['satellite']}"] = t if 1.0 <= t <= 8.0 else np.nan
    return out


def basin_lookup(sids):
    """(sid, 'YYYY-MM-DDTHH:MM') -> BASIN, plus sid -> genesis BASIN, from IBTrACS v04 (ALL)."""
    want = set(sids)
    at, gen = {}, {}
    with open(C.DATA / "ibtracs/ibtracs.ALL.list.v04r01.csv", newline="") as fh:
        rd = csv.reader(fh)
        h = next(rd)
        next(rd)
        i_sid, i_b, i_t = h.index("SID"), h.index("BASIN"), h.index("ISO_TIME")
        for row in rd:
            s = row[i_sid]
            if s in want:
                at[(s, row[i_t][:16].replace(" ", "T"))] = row[i_b]
                gen.setdefault(s, row[i_b])
    return at, gen


def basin_from_sid(s):
    """Basin of genesis from an IBTrACS SID (YYYYDDDHLLlll: hemisphere, latitude, longitude 0-360 E) for storms whose
    v03 SID is not in v04."""
    hemi, lat, lon = s[7], int(s[8:10]), int(s[10:13])
    if hemi == "N":
        if lon < 100:
            return "NI"
        if lon < 180:
            return "WP"
        return "EP" if lon < 260 or (lon < 276 and lat < 16) else "NA"
    return "SI" if lon < 135 else "SA" if 290 <= lon < 345 else "SP"


def band_rows(y, sid, preds, mask, ref="method", other="seq_ens"):
    m = mask
    res = dict(n=int(m.sum()), n_storms=int(len(set(sid[m]))), n_major=int((y[m] >= 96).sum()))
    for k in (ref, other):
        mt = C.metrics(y[m], preds[k][m])
        res[k] = dict(rmse=round(mt["rmse"], 3), rmse_major=round(mt["rmse_major"], 3), bias_major=round(mt["bias_major"], 3))
    if len(set(sid[m])) >= 5:
        b = E.bootstrap_diff(y[m], preds[ref][m], preds[other][m], sid[m])
        res["ref_minus_other"] = {k: b[k] for k in b}
    return res


def part_saved():
    z, keys, y, sid = load_test()
    preds = {k: z[k].astype(np.float64) for k in ("method", "seq_ens", "seqbmc_ens", "cnn_ens", "bmc_ens")}
    out = {}
    # (3) corrected comparators on the test seasons
    preds["seq_ens_corrected"], a1 = corrected("cnnseq_ens3__smooth", preds["seq_ens"])
    preds["seqbmc_ens_corrected"], a2 = corrected("cnnseq_bmc_ens3__smooth", preds["seqbmc_ens"])
    out["corrected"] = dict(knots=G.KNOTS.tolist(), correction_seq=a1.round(3).tolist(), correction_seqbmc=a2.round(3).tolist(),
                            table=acc_table(y, sid, {k: preds[k] for k in ("method", "seq_ens", "seq_ens_corrected",
                                                                          "seqbmc_ens", "seqbmc_ens_corrected")}))
    # (1) Objective Dvorak Technique
    # The 1984 ODT is an eye/central-dense-overcast technique: HURSAT's T numbers never fall below 3.7 (about 55 kt),
    # so below 64 kt it overestimates by about 30 kt on average. It is compared where it applies, on images of 64 kt
    # or more; the all-image numbers are kept in "odt_all_images" for transparency.
    odt_test = odt_lookup(C.TEST_YEARS)
    T = np.array([odt_test.get(k, np.nan) for k in keys])
    have = np.isfinite(T)
    odt_tab = TEN_MIN * np.interp(T, DVORAK_T, DVORAK_KT)
    cover = {}
    for nm, lo, hi in (("all", 0, 999), ("ts", 0, 64), ("h12", 64, 96), ("major", 96, 999), ("hurricane", 64, 999)):
        mm = (y >= lo) & (y < hi)
        cover[nm] = round(100 * float(have[mm].mean()), 2)
    mods = ("method", "seq_ens", "seqbmc_ens", "cnn_ens")
    hur = have & (y >= 64)
    sub = {k: preds[k][hur] for k in mods}
    sub["odt"] = odt_tab[hur]
    alls = {k: preds[k][have] for k in mods}
    alls["odt"] = odt_tab[have]
    out["odt"] = dict(coverage_pct=cover, T_min=float(np.nanmin(T)), T_max=float(np.nanmax(T)), conversion="Dvorak 1984 Atlantic table x 0.88",
                      table=acc_table(y[hur], sid[hur], sub))
    out["odt_all_images"] = dict(table=acc_table(y[have], sid[have], alls))
    # (5) per basin and per satellite
    at, gen = basin_lookup(set(sid))
    times = np.array([k.split("|")[1] for k in keys])
    basin = np.array([at.get((s, t)) or gen.get(s) or basin_from_sid(s) for s, t in zip(sid, times)])
    sat = np.array([k.split("|")[2] for k in keys])
    sat_family = np.array(["FY-2" if s.startswith("FY") else s.split("-")[0].split(" ")[0] for s in sat])
    out["basin"] = {b: band_rows(y, sid, preds, basin == b) for b in sorted(set(basin))}
    out["satellite"] = {s: band_rows(y, sid, preds, sat_family == s) for s in sorted(set(sat_family))}
    out["satellite_detail_n"] = {s: int((sat == s).sum()) for s in sorted(set(sat))}
    (C.RES / "posthoc_ic4_saved.json").write_text(jdump(out) + "\n")
    np.savez_compressed(C.RES / "posthoc_ic4_saved_predictions.npz", keys=keys, y=y, sid=sid, basin=basin, sat=sat,
                        seq_ens_corrected=preds["seq_ens_corrected"], seqbmc_ens_corrected=preds["seqbmc_ens_corrected"],
                        odt_T=T, odt=odt_tab)
    summary(out)


def summary(out):
    for part, v in out.items():
        if isinstance(v, dict) and "table" in v:
            print("==", part)
            for m, r in v["table"]["models"].items():
                d = r.get("ref_minus_this", {})
                print(f"  {m:22s} rmse {r['rmse']:.2f} maj {r['rmse_major']:.2f} bias_maj {r['bias_major']:.2f} "
                      f"w10m {r['accuracy']['within10_major']:.1f}  "
                      + " ".join(f"{b}:{d[b]['diff']:+.2f}[{d[b]['lo']:+.2f},{d[b]['hi']:+.2f}]" for b in d))
    for part in ("basin", "satellite"):
        if part in out:
            print("==", part)
            for k, r in out[part].items():
                d = r.get("ref_minus_other", {})
                print(f"  {k:10s} n {r['n']:6d} storms {r['n_storms']:4d} maj {r['n_major']:5d} ACN {r['method']['rmse']:.2f}/"
                      f"{r['method']['rmse_major']:.2f} CNN-S {r['seq_ens']['rmse']:.2f}/{r['seq_ens']['rmse_major']:.2f} "
                      + " ".join(f"{b}:{d[b]['diff']:+.2f}[{d[b]['lo']:+.2f},{d[b]['hi']:+.2f}]" for b in d))


ANALOG_K, ANALOG_PCA = 10, 64
ANALOG_CHANNELS = ("amp0", "p10", "p50", "p90", "std")


def seq_features(X, rows, dev):
    """Radial ring statistics (ring mean, 10/50/90th percentiles, standard deviation on 31 rings) of the current image
    and the same storm's images 6, 12 and 24 h earlier; missing frames are nan."""
    import spectral as SP
    import train_cnn_seq as S
    ch = [SP.CHANNELS.index(c) for c in ANALOG_CHANNELS]
    F1 = SP.features(X, C.CENTRE["hursat"], dev)[:, ch, :].reshape(len(X), -1)
    fidx = S.frame_index(rows)
    parts = [F1]
    for k in range(fidx.shape[1]):
        f = np.full_like(F1, np.nan)
        ok = fidx[:, k] >= 0
        f[ok] = F1[fidx[ok, k]]
        parts.append(f)
    return np.concatenate(parts, 1)


def knn_mean(Q, B, yb, k, chunk=2048):
    import torch
    Bt = torch.from_numpy(B.astype(np.float32))
    bn = (Bt ** 2).sum(1)
    out = np.empty(len(Q))
    for a in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[a:a + chunk].astype(np.float32))
        d = (q ** 2).sum(1, keepdim=True) - 2 * q @ Bt.T + bn
        idx = d.topk(k, largest=False).indices.numpy()
        out[a:a + chunk] = yb[idx].mean(1)
    return out


def part_analog():
    import torch
    import select_trend as ST
    import analog_t as AT
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    Xd, rd = C.load_hursat(C.DEV_YEARS)
    Fd = seq_features(Xd, rd, dev)
    del Xd
    role = np.array([C.storm_role(r["sid"]) for r in rd])
    yd = np.array([r["wind"] for r in rd], np.float64)
    Xt, rt = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
    Ft = seq_features(Xt, rt, dev)
    del Xt
    tr = role == "train"
    mu, sd = np.nanmean(Fd[tr], 0), np.nanstd(Fd[tr], 0) + 1e-6

    def z(F):
        return np.nan_to_num((F - mu) / sd)

    Zd, Zt = z(Fd), z(Ft)
    rng = np.random.default_rng(0)
    sub = rng.choice(np.flatnonzero(tr), min(20000, int(tr.sum())), replace=False)
    _, _, Vt = np.linalg.svd(Zd[sub] - Zd[sub].mean(0), full_matrices=False)
    P = Vt[:ANALOG_PCA].T
    Bd = Zd[tr] @ P
    ev = ~tr
    p_dev = knn_mean(Zd[ev] @ P, Bd, yd[tr], ANALOG_K)
    p_test = knn_mean(Zt @ P, Bd, yd[tr], ANALOG_K)
    keys_d = np.array([C.key(r) for r in rd])[ev]
    q, r, lag = ST.history(keys_d)
    bl = role[ev] == "blend"
    h = ST.best_history(p_dev, q, r, lag, np.zeros(len(q)), yd[ev], bl)
    keys_t = np.array([C.key(x) for x in rt])
    z0, ktest, y, sid = load_test()
    assert (keys_t == ktest).all()
    qt, rr, lt = ST.history(keys_t)
    k = lt <= h["H"]
    p_test_h = AT.carry_forward(p_test, qt[k], rr[k], np.zeros(int(k.sum())), len(p_test), lt[k], h["tau"])
    va = role[ev] == "val"
    preds = {"method": z0["method"].astype(np.float64), "seq_ens": z0["seq_ens"].astype(np.float64), "analog_knn": p_test_h,
             "analog_knn_raw": p_test}
    out = dict(k=ANALOG_K, pca=ANALOG_PCA, channels=list(ANALOG_CHANNELS), history=dict(H=h["H"], tau=h["tau"]),
               val=C.metrics(yd[ev][va], h["pred"][va]), table=acc_table(y, sid, preds))
    (C.RES / "posthoc_ic4_analog.json").write_text(jdump(out) + "\n")
    np.savez_compressed(C.RES / "posthoc_ic4_analog_predictions.npz", keys=keys_t, analog_knn=p_test_h, analog_knn_raw=p_test)
    summary({"analog": out})


WMSE = ("cnnseq_wmse_seed0", "cnnseq_wmse_seed1", "cnnseq_wmse_seed2")


def part_wmse():
    import select_trend as ST
    import analog_t as AT
    import freeze_seq as FS
    import nets as N
    import train_cnn_seq as S
    ds = [np.load(C.RES / f"dev_{n}.npz") for n in WMSE]
    keys_d, role, yd = ds[0]["keys"], ds[0]["role"], ds[0]["y"].astype(np.float64)
    p_dev = np.mean([d["pred"].astype(np.float64) for d in ds], 0)
    q, r, lag = ST.history(keys_d)
    bl, va = role == "blend", role == "val"
    h = ST.best_history(p_dev, q, r, lag, np.zeros(len(q)), yd, bl)
    sel = np.load(C.RES / "select_aseq_ens3.npz", allow_pickle=True)
    assert (sel["keys"] == keys_d).all()
    dev_cmp = dict(val_wmse=C.metrics(yd[va], h["pred"][va]), val_seq=C.metrics(yd[va], sel["cnnseq_ens3__smooth"][va]),
                   val_method=C.metrics(yd[va], sel["aseq_ens3__smooth_gated"][va]))
    Xt, rt = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
    z0, keys_t, y, sid = load_test()
    assert (np.array([C.key(x) for x in rt]) == keys_t).all()
    fidx = S.frame_index(rt)
    p_raw = np.mean(FS.seq_preds(WMSE, Xt, fidx, N.device()), 0)
    qt, rr, lt = ST.history(keys_t)
    k = lt <= h["H"]
    p_test = AT.carry_forward(p_raw, qt[k], rr[k], np.zeros(int(k.sum())), len(p_raw), lt[k], h["tau"])
    preds = {m: z0[m].astype(np.float64) for m in ("method", "seq_ens", "seqbmc_ens")}
    preds["wmse_ens"], preds["wmse_ens_raw"] = p_test, p_raw
    out = dict(beta=0.5, history=dict(H=h["H"], tau=h["tau"]), dev=dev_cmp, table=acc_table(y, sid, preds))
    (C.RES / "posthoc_ic4_wmse.json").write_text(jdump(out) + "\n")
    np.savez_compressed(C.RES / "posthoc_ic4_wmse_predictions.npz", keys=keys_t, wmse_ens=p_test, wmse_ens_raw=p_raw)
    summary({"wmse": out})


def members(models, direct, embs, keys, bank_y, sel):
    """Per-network ACN-S estimates whose mean is exactly the ensemble estimate: S(p_m) + g(S(y0)) [S(r_m) - S(y0)],
    with r_m network m's two-step comparison from the ensemble first guess y0 and S the selected history average."""
    import select_trend as ST
    import analog_t as AT
    import refine_dev as R
    W, K, T, g = sel["selected"]["W"], sel["selected"]["K"], sel["selected"]["T"], np.array(sel["gate"])
    hs = sel["history"]["aseq_ens3:smooth_gated"]
    y0 = np.mean(direct, 0)
    q, rr, lag = ST.history(keys)
    k = lag <= hs["H"]
    z = np.zeros(int(k.sum()))

    def S(p):
        return AT.carry_forward(p, q[k], rr[k], z, len(p), lag[k], hs["tau"])

    sy0 = S(y0)
    out = []
    for (m, be), p, e in zip(models, direct, embs):
        rm = R.refine_path(m, e, y0, be, bank_y, W, K, T, "mean", sym=False)[-1]
        out.append(S(p) - sy0 + G.apply(g, sy0, S(rm)))
    return np.array(out)


def gauss_fit(e, s):
    """(s0, c) of sigma = sqrt(s0^2 + (c s)^2) by Gaussian maximum likelihood."""
    from scipy.optimize import minimize

    def nll(t):
        v = np.exp(2 * t[0]) + np.exp(2 * t[1]) * s ** 2
        return 0.5 * np.mean(np.log(v) + e ** 2 / v)

    t = minimize(nll, [np.log(5.0), 0.0], method="Nelder-Mead").x
    return float(np.exp(t[0])), float(np.exp(t[1]))


def calib(e, sig, y):
    from scipy.stats import norm, spearmanr
    res = {}
    for nm, m in (("all", np.ones(len(y), bool)), ("major", y >= 96)):
        cov = {str(p): round(100 * float(np.mean(np.abs(e[m]) <= norm.ppf(0.5 + p / 200) * sig[m])), 2) for p in (50, 80, 90, 95)}
        qs = np.quantile(sig[m], [0, .2, .4, .6, .8, 1])
        qi = np.clip(np.searchsorted(qs, sig[m], side="right") - 1, 0, 4)
        res[nm] = dict(coverage_pct=cov, spearman_abs_err_spread=round(float(spearmanr(np.abs(e[m]), sig[m])[0]), 3),
                       rmse_by_spread_quintile=[round(float(np.sqrt(np.mean(e[m][qi == j] ** 2))), 3) for j in range(5)],
                       mean_sigma_by_quintile=[round(float(sig[m][qi == j].mean()), 3) for j in range(5)])
    return res


def part_spread():
    import torch
    import train_analog_seq as TAS
    import train_cnn_seq as S
    import nets as N
    sel = json.loads((C.RES / "select_aseq_ens3.json").read_text())
    drows = C.hursat_meta(C.DEV_YEARS)
    drole = np.array([C.storm_role(r["sid"]) for r in drows])
    bank_y = np.array([r["wind"] for r in drows], np.float64)[drole == "train"]
    loaded = [TAS.load(f"aseq_seed{s}") for s in (0, 1, 2)]
    mb = [(m, be) for m, _, be in loaded]
    # development (blend: fit the interval scale; val: check)
    d0 = loaded[0][1]
    keys_d, role, yd = d0["keys"], d0["role"], d0["y"].astype(np.float64)
    md = members(mb, [d["direct"].astype(np.float64) for _, d, _ in loaded],
                 [d["emb"].astype(np.float32) for _, d, _ in loaded], keys_d, bank_y, sel)
    pd_, sd_ = md.mean(0), md.std(0, ddof=1)
    seln = np.load(C.RES / "select_aseq_ens3.npz", allow_pickle=True)
    dev_gap = float(np.max(np.abs(pd_ - seln["aseq_ens3__smooth_gated"])))
    bl, va = role == "blend", role == "val"
    s0, c = gauss_fit((pd_ - yd)[bl], sd_[bl])
    # test
    dev = N.device()
    Xt, rt = C.load_hursat(C.TEST_YEARS, allow_protected={"test-primary"})
    z0, keys_t, y, sid = load_test()
    assert (np.array([C.key(x) for x in rt]) == keys_t).all()
    fidx = S.frame_index(rt)
    direct, embs = [], []
    for m, _, _ in loaded:
        net = TAS.SeqAnalogNet(scale=m.scale).to(dev)
        net.load_state_dict(m.state_dict())
        p, e = TAS.predict_tta(net.cnn, Xt, np.arange(len(Xt)), fidx, C.CENTRE["hursat"], dev)
        direct.append(p.astype(np.float64))
        embs.append(e.astype(np.float16).astype(np.float32))
        print("predicted member", flush=True)
    mt = members(mb, direct, embs, keys_t, bank_y, sel)
    pt, st = mt.mean(0), mt.std(0, ddof=1)
    test_gap = float(np.max(np.abs(pt - z0["method"])))
    sig_d = np.sqrt(s0 ** 2 + (c * sd_) ** 2)
    sig_t = np.sqrt(s0 ** 2 + (c * st) ** 2)
    out = dict(members=3, fit=dict(s0=round(s0, 3), c=round(c, 3), on="blend storms"),
               reproduction=dict(max_abs_dev_gap=round(dev_gap, 4), max_abs_test_gap=round(test_gap, 4)),
               mean_raw_spread=dict(test=round(float(st.mean()), 3), test_major=round(float(st[y >= 96].mean()), 3)),
               val=calib(pd_[va] - yd[va], sig_d[va], yd[va]), test=calib(pt - y, sig_t, y))
    (C.RES / "posthoc_ic4_spread.json").write_text(jdump(out) + "\n")
    np.savez_compressed(C.RES / "posthoc_ic4_spread_predictions.npz", keys=keys_t, members=mt.astype(np.float32), sigma=sig_t)
    print(jdump(out))


if __name__ == "__main__":
    {"saved": part_saved, "analog": part_analog, "wmse": part_wmse, "spread": part_spread}[sys.argv[1]]()

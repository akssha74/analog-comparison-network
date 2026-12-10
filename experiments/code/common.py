"""Shared data access, storm split and metrics.

Images are storm-centred 128 x 128 IR window crops on a 0.07 deg grid (HURSAT-B1 v06 IRWIN; GOES ABI band 13).
Rows with an extraction/validity exclusion or a best-track wind below 25 kt are dropped, as are duplicate copies of
the same storm, time and satellite. Southern-hemisphere images
are mirrored in latitude so that every storm rotates cyclonically in the same sense.

Roles (fixed before any model was trained):
  development   HURSAT 1998-2008, split by storm into train / blend / val with a salted hash
  test-primary  HURSAT 2009-2015 (opened once, after the method is frozen)
  reserve       HURSAT 1981-1997 (not opened)
  abi-tune      GOES ABI 2019-2021 (fine-tuning for the transfer check)
  test-transfer GOES ABI 2022-2025 (opened once, after the method is frozen)
"""
import csv
import hashlib
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
DATA, DER, FEAT, MODELS, RES = (STUDY / "data", STUDY / "experiments/derived", STUDY / "experiments/features",
                                STUDY / "data/models", STUDY / "experiments/results")
DEV_YEARS, TEST_YEARS, RESERVE_YEARS = range(1998, 2009), range(2009, 2016), range(1981, 1998)
ABI_TUNE, ABI_TEST = range(2019, 2022), range(2022, 2026)
MIN_WIND = 25.0
SPLIT_SALT = "tc-intensity-method-2026-10-05"
CENTRE = {"hursat": 64.0, "abi": 63.5}
PROTECTED = {"test-primary": TEST_YEARS, "reserve": RESERVE_YEARS, "test-transfer": ABI_TEST}


def storm_role(sid):
    u = int(hashlib.sha256(f"{SPLIT_SALT}|{sid}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return "train" if u < 0.70 else "blend" if u < 0.85 else "val"


def _guard(years, allow_protected):
    for name, yrs in PROTECTED.items():
        if set(years) & set(yrs) and name not in allow_protected:
            raise PermissionError(f"{name} years {list(yrs)[0]}-{list(yrs)[-1]} are protected; pass allow_protected={{'{name}'}}")


def _hursat_rows(y):
    """Kept row indices and row dicts. HURSAT ships some GOES-9 images twice (GOE-9 and GOES9 file names); only the
    first image per storm, time and satellite is kept."""
    R = list(csv.DictReader(open(DER / f"images_{y}.csv")))
    keep, seen = [], set()
    for i, r in enumerate(R):
        if r["exclude"] or r["WindSpd"] in ("", "nan") or float(r["WindSpd"]) < MIN_WIND:
            continue
        k = (r["sid"], r["time"], r["satellite"] or r["sat"])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    rows = [dict(sid=R[i]["sid"], time=R[i]["time"], year=y, sat=R[i]["satellite"] or R[i]["sat"], wind=float(R[i]["WindSpd"]),
                 lat=float(R[i]["CentLat"]), lon=float(R[i]["CentLon"]), vza=float(R[i]["VZA"] or "nan"), archive="hursat")
            for i in keep]
    return len(R), keep, rows


def hursat_meta(years, allow_protected=()):
    """Row dicts only (same filter and order as load_hursat)."""
    _guard(years, allow_protected)
    return [r for y in years for r in _hursat_rows(y)[2]]


def key(r):
    return f"{r['sid']}|{r['time']}|{r['sat']}"


def load_hursat(years, allow_protected=()):
    """Images (N,128,128) float16 and row dicts, SH mirrored."""
    _guard(years, allow_protected)
    X, rows = [], []
    for y in years:
        z = np.load(DATA / f"hursat/hursat_{y}.npz")["X"]
        n, keep, R = _hursat_rows(y)
        assert n == len(z), (y, n, len(z))
        X.append(z[keep])
        rows += R
    X = np.concatenate(X)
    sh = np.array([r["lat"] < 0 for r in rows])
    X[sh] = X[sh, ::-1, :]
    return X, rows


def abi_excluded(r):
    return bool(r["error"]) or float(r["valid_frac"] or 0) < 0.95


def load_abi(years, allow_protected=(), path="nearest"):
    """ABI band-13 crops on the 0.07 deg grid: path "nearest" (nearest 2-km pixel) or "area" (area average)."""
    _guard(years, allow_protected)
    X, rows = [], []
    for y in years:
        z = np.load(DATA / f"abi/abi_{y}.npz")[f"X_{path}"]
        R = list(csv.DictReader(open(DER / f"abi_images_{y}.csv")))
        assert len(R) == len(z), (y, len(R), len(z))
        keep = [i for i, r in enumerate(R) if not abi_excluded(r) and r["wind_kt"] not in ("", "nan") and float(r["wind_kt"]) >= MIN_WIND]
        X.append(z[keep])
        for i in keep:
            r = R[i]
            rows.append(dict(sid=r["sid"], time=r["time"], year=y, sat=r["sat"], wind=float(r["wind_kt"]), lat=float(r["lat"]),
                             lon=float(r["lon"]), vza=float(r["vza_file"] or "nan"), archive="abi"))
    X = np.concatenate(X)
    sh = np.array([r["lat"] < 0 for r in rows])
    X[sh] = X[sh, ::-1, :]
    return X, rows


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    out = dict(n=int(len(y)), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)))
    for name, lo, hi in (("ts", 0, 64), ("h12", 64, 96), ("major", 96, 999)):
        m = (y >= lo) & (y < hi)
        out[f"rmse_{name}"] = float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else float("nan")
        out[f"bias_{name}"] = float(np.mean(e[m])) if m.any() else float("nan")
        out[f"n_{name}"] = int(m.sum())
    out["slope"] = float(np.polyfit(y, p, 1)[0])
    return out

"""Extract masked central IRWIN crops and per-image metadata from HURSAT tarballs (inputs and labels only).

Per storm season (SID year): data/dataset/hursat_<year>.npz with X (N, 128, 128) float16 brightness
temperature (NaN where fill or implausible), and experiments/derived/images_<year>.csv with one row
per image (member, sid, time, satellite, VZA, wind, eye probability, ODT T number, scan start,
implausible share and valid fraction in the crop). Registered rules: Tb outside 160-330 K masked;
images with > 5% implausible pixels in the central crop flagged for exclusion.
Usage: build_dataset.py <year> [<year> ...]
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hursat_io as H

STUDY = Path(__file__).resolve().parents[2]
SRC = STUDY / "data/hursat"
OUT = STUDY / "data/dataset"
DER = STUDY / "experiments/derived"
CROP = 128
C0 = (H.GRID - CROP) // 2
FIELDS = ["member", "tarball", "sid", "name", "time", "sat", "vza_file", "wind_file", "VZA", "WindSpd", "SubSatLon", "CentLat", "CentLon",
          "odt84", "eye_prob", "satellite", "time_start", "implausible_share", "valid_frac", "empty_fields", "exclude"]


def one_tar(args):
    year, tarball, members = args
    X, rows = [], []
    with H.open_tar(SRC / str(year) / tarball) as t:
        for m in members:
            try:
                ir, meta = H.read_member(t, m["member"])
            except Exception as e:  # corrupt member: recorded, not silently dropped
                err = {k: "" for k in FIELDS}
                err.update(member=m["member"], tarball=tarball, sid=m["sid"], name=m["name"], sat=m["sat"],
                           vza_file=m["vza"], wind_file=m["wind"], exclude=f"read-error:{type(e).__name__}")
                rows.append(err)
                X.append(np.full((CROP, CROP), np.nan, np.float16))
                continue
            crop = ir[C0:C0 + CROP, C0:C0 + CROP]
            raw_bad = meta["implausible_share"]
            valid = float(np.isfinite(crop).mean())
            excl = "implausible>5%" if raw_bad > 0.05 else ("valid<90%" if valid < 0.9 else "")
            if not excl and ("VZA" in meta["empty_fields"] or "WindSpd" in meta["empty_fields"]):
                excl = "empty-VZA-or-wind"
            X.append(crop.astype(np.float16))
            rows.append(dict(member=m["member"], tarball=tarball, sid=m["sid"], name=m["name"],
                             time=f"{m['y']}-{m['m']}-{m['d']}T{m['hhmm'][:2]}:{m['hhmm'][2:]}", sat=m["sat"],
                             vza_file=m["vza"], wind_file=m["wind"], **{k: meta.get(k, "") for k in H.SCALARS if k in FIELDS},
                             satellite=meta["satellite"], time_start=meta["time_start"], implausible_share=round(raw_bad, 5),
                             empty_fields=meta["empty_fields"],
                             valid_frac=round(valid, 4), exclude=excl))
    return np.stack(X) if X else np.zeros((0, CROP, CROP), np.float16), rows


def build(year):
    members = {}
    for r in csv.DictReader(open(SRC / f"index_{year}.csv")):
        members.setdefault(r["tarball"], []).append(r)
    jobs = [(year, tb, ms) for tb, ms in sorted(members.items())]
    Xs, rows = [], []
    with ProcessPoolExecutor(8) as ex:
        for X, rr in ex.map(one_tar, jobs):
            Xs.append(X)
            rows += rr
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"hursat_{year}.npz", X=np.concatenate(Xs))
    with open(DER / f"images_{year}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(year, "images", len(rows), "excluded", sum(bool(r["exclude"]) for r in rows), flush=True)


if __name__ == "__main__":
    for y in sys.argv[1:]:
        build(int(y))

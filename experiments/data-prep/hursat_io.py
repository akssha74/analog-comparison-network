"""Read HURSAT-B1 v06 members (netCDF4/HDF5) from storm tarballs.

Semantics (from the file attributes, verified on 2005 KATRINA):
- IRWIN: 10.2-11.2 um brightness temperature, int16, K = raw*0.01 + 200, fill -20100; ISCCP B1
  data after HIRS-based temporal normalisation (per-file Cal_Scale/Cal_Offset return ISCCP values).
- VZA: view zenith angle at the storm centre (deg); SubSatLon: sub-satellite longitude (deg E).
- WindSpd: IBTrACS maximum sustained wind interpolated to image time (kt); CentLat/CentLon: centre.
- odt84: T number from the 1984 Objective Dvorak Technique; eye_prob: ARCHER eye probability (%).
- Grid: 301 x 301 Mercator-like, 0.07 deg, centred on the storm.
"""
import io
import tarfile

import h5py
import numpy as np

IRWIN_SCALE, IRWIN_OFFSET, IRWIN_FILL = 0.01, 200.0, -20100
TB_VALID = (160.0, 330.0)   # K; Meteosat-5/7 images carry 2-4% implausible non-fill pixels (sentinel test)
HURSAT_DIR_KEY = "sid-year"
SAT_CANON = {"GOES9": "GOE-9"}  # filename name variant; Satellite_Name attribute is GOES-9 in both  # tarballs are foldered by the storm's SID (genesis) year, not the image year
GRID = 301
RES_DEG = 0.07
SCALARS = ("VZA", "SubSatLon", "SubSatLat", "WindSpd", "CentPrs", "CentLat", "CentLon", "odt84", "eye_prob")


def read_member(tar, member):
    raw = tar.extractfile(member).read()
    with h5py.File(io.BytesIO(raw), "r") as h:
        ir = np.array(h["IRWIN"])[0].astype(np.float32)
        ir = np.where(ir == IRWIN_FILL, np.nan, ir * IRWIN_SCALE + IRWIN_OFFSET)
        bad = np.isfinite(ir) & ((ir < TB_VALID[0]) | (ir > TB_VALID[1]))
        ir[bad] = np.nan
        meta = {}
        for k in SCALARS:
            if k in h:
                v = np.array(h[k]).ravel()
                meta[k] = float(v[0]) if v.size else float("nan")  # some files store an empty scalar
        meta["empty_fields"] = ";".join(k for k in SCALARS if k in h and np.array(h[k]).size == 0)
        meta["satellite"] = h.attrs["Satellite_Name"].decode() if "Satellite_Name" in h.attrs else ""
        meta["implausible_share"] = float(bad.sum() / max(np.isfinite(ir).sum() + bad.sum(), 1))
        meta["b1_file"] = h.attrs["B1_file"].decode() if "B1_file" in h.attrs else ""
        meta["time_start"] = h.attrs["time_coverage_start"].decode() if "time_coverage_start" in h.attrs else ""
    assert ir.shape == (GRID, GRID)
    return ir, meta


def tar_path(root, sid, tarball):
    return root / sid[:4] / tarball


def open_tar(path):
    return tarfile.open(path)

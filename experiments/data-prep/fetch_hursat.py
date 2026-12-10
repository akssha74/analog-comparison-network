"""Download HURSAT-B1 v06 storm tarballs (NOAA NCEI, public domain) and index member filenames.

Member filename semantics (verified on 2005 KATRINA):
  <SID>.<NAME>.<YYYY>.<MM>.<DD>.<HHMM>.<VZA deg>.<SAT>.<WIND kt>.hursat-b1.v06.nc
The index reads filenames only (no pixel values): data/hursat/index_<year>.csv.
--region io keeps only storms with genesis longitude 30-100 E (SID digits 11-13), for the pre-1998 Indian Ocean
record-homogeneity consequence; its index is written as index_<year>.csv with region=io recorded in each row.
Usage: fetch_hursat.py [--region io] <year> [<year> ...]
"""
import csv
import re
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
OUT = STUDY / "data/hursat"
BASE = "https://www.ncei.noaa.gov/data/hurricane-satellite-hursat-b1/archive/v06/{y}/"
MEMBER = re.compile(r"^(?P<sid>\d{7}[NS]\d{5})\.(?P<name>[^.]+)\.(?P<y>\d{4})\.(?P<m>\d{2})\.(?P<d>\d{2})\.(?P<hhmm>\d{4})\."
                    r"(?P<vza>\d+)\.(?P<sat>[^.]+)\.(?P<wind>\d+)\.hursat-b1\.v06\.nc$")

assert MEMBER.match("2005236N23285.KATRINA.2005.08.23.1800.71.GOE-10.026.hursat-b1.v06.nc").group("vza") == "71"


def listing(y):
    html = urllib.request.urlopen(BASE.format(y=y), timeout=120).read().decode()
    return sorted(set(re.findall(r'href="(HURSAT_b1_v06_[^"]+\.tar\.gz)"', html)))


def get(y, name):
    dst = OUT / str(y) / name
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(BASE.format(y=y) + name, timeout=600) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dst)
            return dst
        except Exception:
            if attempt == 3:
                raise
    return dst


def in_region(name, region):
    if region is None:
        return True
    sid = re.search(r"HURSAT_b1_v06_(\d{7}[NS]\d{5})_", name).group(1)
    return region == "io" and 30 <= int(sid[-3:]) <= 100


def index_year(y, region=None):
    names = [n for n in listing(y) if in_region(n, region)]
    with ThreadPoolExecutor(4) as ex:
        paths = list(ex.map(lambda n: get(y, n), names))
    rows = []
    for p in paths:
        with tarfile.open(p) as t:
            for m in t.getnames():
                g = MEMBER.match(Path(m).name)
                if g:
                    rows.append(dict(tarball=p.name, member=m, region=region or "all", **g.groupdict()))
    with open(OUT / f"index_{y}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tarball", "member", "region", "sid", "name", "y", "m", "d", "hhmm", "vza", "sat", "wind"])
        w.writeheader()
        w.writerows(rows)
    print(y, "storms", len(names), "images", len(rows), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    region = None
    if args and args[0] == "--region":
        region, args = args[1], args[2:]
    for y in args:
        index_year(int(y), region)

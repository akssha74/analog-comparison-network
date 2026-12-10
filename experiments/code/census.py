"""Development data census (rows passing the fixed filter): images and storms by role and intensity band.
Writes experiments/results/census_dev.json."""
import json
from collections import Counter

import numpy as np

import common as C


def main():
    rows = C.hursat_meta(C.DEV_YEARS)
    role = np.array([C.storm_role(r["sid"]) for r in rows])
    y = np.array([r["wind"] for r in rows])
    sid = np.array([r["sid"] for r in rows])
    out = dict(images=len(rows), storms=int(len(set(sid))), sh_images=int(sum(r["lat"] < 0 for r in rows)))
    for rl in ("train", "blend", "val"):
        m = role == rl
        out[rl] = dict(images=int(m.sum()), storms=int(len(set(sid[m]))), major=int((y[m] >= 96).sum()),
                       h12=int(((y[m] >= 64) & (y[m] < 96)).sum()), ts=int((y[m] < 64).sum()))
    out["satellites"] = dict(Counter(r["sat"] for r in rows).most_common())
    (C.RES / "census_dev.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "satellites"}))


if __name__ == "__main__":
    main()

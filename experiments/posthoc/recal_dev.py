"""Post-hoc development check requested in review: can an intensity-dependent recalibration of the sequence CNN,
fitted on the same blend storms as the ACN-S gate, close its gap to ACN-S?

Development storms only (no test image is used). The recalibration is the gate's piecewise-linear form applied to the
CNN's own history-averaged estimate p: p + c(p), with c linear between knots 25, 45, 65, 85, 105 and 125 kt (constant
beyond), fitted by least squares on blend storms; it is scored on validation storms against ACN-S.
Writes experiments/results/posthoc_recal_dev.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "experiments/code"))
import common as C  # noqa: E402
import eval_dev as E  # noqa: E402
import gate as G  # noqa: E402


def main():
    z = np.load(C.RES / "select_aseq_ens3.npz", allow_pickle=True)
    y, role = z["y"].astype(np.float64), z["role"]
    sid = np.array([k.split("|")[0] for k in z["keys"]])
    bl, va = role == "blend", role == "val"
    method = z["aseq_ens3__smooth_gated"].astype(np.float64)
    out = {}
    for name in ("cnnseq_ens3__smooth", "cnnseq_bmc_ens3__smooth"):
        p = z[name].astype(np.float64)
        B = G.basis(p)
        a = np.linalg.lstsq(B[bl], (y - p)[bl], rcond=None)[0]
        q = p + B @ a
        out[name] = dict(correction_at_knots=a.round(3).tolist(),
                         raw=C.metrics(y[va], p[va]), recalibrated=C.metrics(y[va], q[va]),
                         method_minus_recalibrated=E.bootstrap_diff(y[va], method[va], q[va], sid[va]))
    out["method"] = C.metrics(y[va], method[va])
    (C.RES / "posthoc_recal_dev.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, json.dumps(v)[:900])


if __name__ == "__main__":
    main()

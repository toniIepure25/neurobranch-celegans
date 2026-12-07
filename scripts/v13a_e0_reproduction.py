"""Independent full replay of the historical E0 conditional rows."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import coverage_marginal, coverage_simultaneous, gaussian_nll, joint_law
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
V13 = ROOT / ".research" / "neurobranch-v13"
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def main():
    by, split, _ = load_split()
    test = split["test"]
    Y = {t: by[t].Y[320:] for t in test}
    out = {}
    for mid in ("M4", "M5"):
        p = load_params(mid)
        rows = json.load(gzip.open(V13 / "raw" / f"conditional_{mid}.json.gz", "rt"))
        bykey = {(r["test"], r["origin"], r["window_horizon"], r["horizon"]): r for r in rows}
        maxd = {k: 0.0 for k in ("marginal", "simultaneous", "nll")}
        count = {k: 0 for k in maxd}
        for te in test:
            yy = Y[te]
            for t in range(8, len(yy) - 21, 12):
                x0 = np.r_[yy[t], yy[t] - yy[t - 1], 1.0]
                laws = {H: joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0, H) for H in (5, 10, 20)}
                for H in (5, 10, 20):
                    for h in range(1, H + 1):
                        row = bykey.get((te, t, H, h))
                        if row is None:
                            continue
                        m = laws[H].means[h - 1]
                        y = yy[t + h]
                        vals = {
                            "marginal": coverage_marginal(y, m, p["Q"], 0.90),
                            "simultaneous": float(coverage_simultaneous(y, m, p["Q"], 0.90)),
                            "nll": gaussian_nll(m, y, p["Q"], ridge=1e-10),
                        }
                        for k, f in (("marginal", "e0_marginal_90"), ("simultaneous", "e0_simultaneous_90"), ("nll", "e0_nll")):
                            maxd[k] = max(maxd[k], abs(vals[k] - row[f]))
                            count[k] += 1
        out[mid] = {"counts": count, "max_abs_difference": maxd}
    (OUT / "e0_reproduction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

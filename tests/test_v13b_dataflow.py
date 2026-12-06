from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import coverage_marginal, joint_law
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")


def test_m4_h5_archived_row_matches_target_and_coverage():
    by, split, _ = load_split()
    te = split["test"][0]
    yy = by[te].Y[320:]
    p = load_params("M4")
    t = 8
    law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                    np.r_[yy[t], yy[t] - yy[t - 1], 1.0], 5)
    target = yy[t + 5]
    assert target.shape == (23,)
    cov = coverage_marginal(target, law.means[4], law.covariances[4], 0.90)
    rows = json.load(gzip.open(ROOT / ".research" / "neurobranch-v13" / "raw" / "conditional_M4.json.gz", "rt"))
    row = next(r for r in rows if r["test"] == te and r["origin"] == t and r["horizon"] == 5 and r["window_horizon"] == 20)
    assert cov == row["e1_marginal_90"]
    # Target is the fifth future observation after the origin, not yy[t+4].
    assert not np.array_equal(target, yy[t + 4])

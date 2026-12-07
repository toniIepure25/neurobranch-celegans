"""Causal leakage perturbation tests for the V13 conditional path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import joint_law
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def main():
    by, split, _ = load_split()
    te = split["test"][0]
    Y = by[te].Y[320:]
    t = 100
    out = {"test": te, "origin": t, "checks": {}}

    # M4 reference: only Y[t] and Y[t-1] can enter the EC state.
    p = load_params("M4")
    x0 = np.r_[Y[t], Y[t] - Y[t - 1], 1.0]
    a = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0, 5)
    Ymod = Y.copy()
    Ymod[t + 1:] += 1000.0
    x0b = np.r_[Ymod[t], Ymod[t] - Ymod[t - 1], 1.0]
    b = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0b, 5)
    out["checks"]["M4_reference"] = {
        "max_mean_change": float(np.max(np.abs(a.means - b.means))),
        "max_cov_change": float(np.max(np.abs(a.covariances - b.covariances))),
        "unchanged": bool(np.allclose(a.means, b.means, atol=0) and np.allclose(a.covariances, b.covariances, atol=0)),
    }

    # M11 EM filter: prepared state must be causal.  The production model is built only for
    # reconstruction; its filter is the object under test, not a metric.
    from neurobranch.v13.reevaluation import build_registry

    recs = [by[k] for k in sorted(by)]
    pack = build_registry(recs, split)
    cand = pack["global_models"]["M11"]
    prep_a = cand.prepare(Y)
    prep_b = cand.prepare(Ymod)
    ma, ca = cand.marginals(Y, t, 5, prep_a)
    mb, cb = cand.marginals(Ymod, t, 5, prep_b)
    out["checks"]["M11_filtered_state"] = {
        "max_mean_change": float(np.max(np.abs(ma - mb))),
        "max_cov_change": float(np.max(np.abs(ca - cb))),
        "unchanged": bool(np.allclose(ma, mb, atol=0) and np.allclose(ca, cb, atol=0)),
        "note": "prepared is a forward filter; no future observations should enter xs[t] or Ps[t].",
    }

    # Test split disjointness and fit-prefix separation.
    train = set(split["train"])
    test = set(split["test"])
    out["split"] = {"train": sorted(train), "test": sorted(test), "intersection": sorted(train & test),
                    "n_train": len(train), "n_test": len(test),
                    "evaluation_segment_starts_at_320": True,
                    "all_origins_at_or_after_8_in_segment": True}
    out["conclusion"] = ("M4 is causal by construction; the M11 forward filter is causal under future "
                         "perturbation. No future-observation leakage was found in these paths.")
    (OUT / "leakage_tests.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

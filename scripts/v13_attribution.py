"""Standalone failure-attribution diagnostics (Q innovation and prefix refit)."""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurobranch.v13.reevaluation import _from_ec, build_registry, evaluate_conditional
from neurobranch.v12.data import load_baskoylu
from neurobranch.v12.experiments import _fit_p3_like, _p3_forecast
from neurobranch.v12.metrics import stable_cov

from v13_run import split_recs, summarize_conditional

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".research" / "neurobranch-v13"


def main():
    t0 = time.perf_counter()
    recs, _ = load_baskoylu()
    split = split_recs(recs)
    by = {r.recording_id: r for r in recs}
    Y = {k: v.Y[320:] for k, v in by.items()}
    test_ids = list(split["test"])
    pack = build_registry(recs, split)
    m4 = pack["global_models"]["M4"]
    out = {"q_empirical": {}, "local_prefix": {}}
    for te in test_ids:
        yy = Y[te]
        starts = list(range(8, len(yy) - 6, 12))
        pred = np.array([_p3_forecast(m4.v12_model, yy, t, 1)[0] for t in starts])
        truth = np.array([yy[t + 1] for t in starts])
        Qemp = stable_cov(truth - pred, 0.1)
        c = replace(m4, Q=Qemp, base_q=Qemp)
        item = evaluate_conditional(c, yy, starts, horizons=(1, 5), joint_horizons=(5,))
        for row in item["rows"]:
            row["test"] = te
        out["q_empirical"].setdefault("Q_empirical_h1", []).extend(item["rows"])
        print("Qemp", te, flush=True)
    out["q_empirical_summary"] = {
        "Q_empirical_h1": summarize_conditional(out["q_empirical"]["Q_empirical_h1"], "Q_empirical_h1", horizons=(1, 5), joint_horizons=(5,))
    }
    for te in test_ids:
        Yp = by[te].Y[:320]
        p = _fit_p3_like([Yp], "local_prefix")
        c = _from_ec(p, "M4_local_prefix", "local prefix EC", "V13 diagnostic; prefix only")
        item = evaluate_conditional(c, Y[te], list(range(8, len(Y[te]) - 6, 12)), horizons=(1, 5), joint_horizons=(5,))
        for row in item["rows"]:
            row["test"] = te
        out["local_prefix"].setdefault("M4_local_prefix", []).extend(item["rows"])
        print("local", te, flush=True)
    out["local_prefix_summary"] = {
        "M4_local_prefix": summarize_conditional(out["local_prefix"]["M4_local_prefix"], "M4_local_prefix", horizons=(1, 5), joint_horizons=(5,))
    }
    (OUT / "raw" / "failure_attribution.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"runtime_seconds": time.perf_counter() - t0}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (OUT / "raw" / "attribution_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise

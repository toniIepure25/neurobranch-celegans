"""Bounded context/horizon sensitivity: targeted, not full factorial."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import mse, prediction_score
from neurobranch.v14 import M4Law, Persistence, RidgeNLinear, load_split, windows

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v14\raw")
OUT.mkdir(parents=True, exist_ok=True)


def run(split, C, H):
    train = windows(split, split.train, C, H, stride=16)
    test = windows(split, split.test, C, H, stride=16)
    out = {}
    ref = Persistence().predict(test)
    out["E0_persistence"] = {"mse": mse(ref, test.y), "prediction_score": 0.0}
    for name, model in (("E1_nlinear", RidgeNLinear(alpha=1.0)), ("N6_m4", M4Law("M4"))):
        model.fit(train)
        p = model.predict(test, split) if name == "N6_m4" else model.predict(test)
        out[name] = {"mse": mse(p, test.y), "prediction_score": prediction_score(p, test.y, ref)}
    return {"context": C, "horizon": H, "n_test_windows": len(test.x), "models": out}


def main():
    t0 = time.time(); s = load_split(2027); rows = []
    for C in (12, 24, 48):
        rows.append(run(s, C, 16))
    for H in (5, 20):
        rows.append(run(s, 48, H))
    doc = {"schema": "v14-context-horizon-v1", "rows": rows,
           "notes": ["Targeted grid, not full factorial.", "M4 uses its native EC prefix state and is only a horizon sensitivity.",
                     "Persistence is the common reference in every row."], "runtime_seconds": time.time() - t0}
    (OUT / "context_horizon_results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()

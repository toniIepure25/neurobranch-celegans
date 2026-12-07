"""V14 population-conditioning mechanism probe with negative controls."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import mse, prediction_score
from neurobranch.v14 import M4Law, Persistence, load_split, windows
from neurobranch.v14.population import LocalLinear, PopulationLinear, SharedLocal

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v14\raw")


def main():
    t0 = time.time(); s = load_split(2027); C, H = 48, 16
    train = windows(s, s.train, C, H, stride=16); test = windows(s, s.test, C, H, stride=16)
    ref = Persistence().predict(test)
    out = {"E0_persistence": {"mse": mse(ref, test.y), "prediction_score": 0.0, "params": 0}}
    models = {"P0_local": LocalLinear(), "P1_shared_local": SharedLocal(),
              "P2_aligned": PopulationLinear("aligned"), "P3_misaligned": PopulationLinear("misaligned"),
              "P4_noise": PopulationLinear("noise"), "P6_m4": M4Law("M4")}
    for name, m in models.items():
        ts = time.time(); m.fit(train)
        p = m.predict(test, s) if name == "P6_m4" else m.predict(test)
        out[name] = {"mse": mse(p, test.y), "prediction_score": prediction_score(p, test.y, ref),
                     "params": int(getattr(m, "params", 0)), "runtime_seconds": time.time() - ts}
    doc = {"schema": "v14-population-probe-v1", "context": C, "horizon": H, "n_test_windows": len(test.x),
           "results": out, "notes": ["Independent linear probe, not POCO and not a biological coupling test.",
                                     "P2 must beat P0, P3 and P4; no causal interpretation."],
           "runtime_seconds": time.time() - t0}
    (OUT / "population_results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()

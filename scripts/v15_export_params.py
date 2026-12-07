"""Archive the frozen V15 selected linear coefficients and replay check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurobranch.v15 import DirectRidge, common_windows, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v15" / "raw"
C, H, ALPHA = 96, 16, 100.0


def main():
    split = load_split(2027)
    tr = common_windows(split, split.train, C, H, min_origin=192)
    te = common_windows(split, split.test, C, H, min_origin=192)
    m = DirectRidge(mode="shared", feature="raw", alpha=ALPHA).fit(tr)
    p = m.predict(te)
    z = np.load(OUT / "v15_deterministic_predictions.npz")
    archived = z["pred_L1_C96"]
    diff = float(np.max(np.abs(p - archived)))
    np.savez_compressed(OUT / "v15_fitted_models.npz", selected_W=m.W, selected_xm=m.xm,
                        selected_xs=m.xs, selected_ym=m.ym, alpha=np.asarray([ALPHA]),
                        context=np.asarray([C]))
    doc = {"schema": "v15-param-replay-v1", "max_abs_difference": diff,
           "shape": list(p.shape), "params": int(m.params),
           "coefficient_shapes": {k: list(np.asarray(v).shape) for k, v in
                                  (("W", m.W), ("xm", m.xm), ("xs", m.xs), ("ym", m.ym))}}
    (OUT / "v15_param_replay.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()

"""Stage C at the selected raw-context length C=96 (development only)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from neurobranch.v15 import common_windows, load_split

sys.path.insert(0, str(Path(__file__).parent))
from v15_stage_abc import cv_select  # noqa: E402

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v15\raw")


def main():
    t0 = time.time(); split = load_split(2027)
    C = 96
    train = common_windows(split, split.train, C, 16, min_origin=192)
    cfg = {"feature": "raw", "mode": "shared", "context": C}
    rows = {}
    for stem in ("L0", "L1", "L2", "L3"):
        best = cv_select(stem, cfg, train, split)
        rows[stem] = best
        print(stem, best["alpha"], best["cv_mse"], flush=True)
    doc = {"schema": "v15-stage-c-context-v1", "context": C, "feature": "raw",
           "candidates": rows, "runtime_seconds": time.time() - t0,
           "note": "LORO inside 16 train recordings; test not loaded."}
    (OUT / "stage_c_context.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"best": min(rows, key=lambda k: rows[k]["cv_mse"]),
                      "runtime": doc["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()

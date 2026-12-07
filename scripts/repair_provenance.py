"""Repair merged experiment provenance after a per-fold aggregation.

``aggregate_folds.py`` keeps the provenance of the first fold file, so a merged
``real_loocv.json`` would otherwise claim ``folds: [one entry]``.  This script rebuilds
the fold table from the per-result records (which carry the same fields) and rewrites
derived counters.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/hsd/real_loocv.json")
payload = json.loads(path.read_text(encoding="utf-8"))
results = payload["results"]

folds: dict[str, dict] = {}
for row in results:
    folds.setdefault(
        row["held_out"],
        {
            "held_out": row["held_out"],
            "n_neurons": row["n_neurons"],
            "n_train_animals": row["n_train_animals"],
            "filled_columns": row["filled_columns"],
            "n_windows": row["n_windows"],
        },
    )
ordered = [folds[k] for k in sorted(folds)]
payload["provenance"]["folds"] = ordered
payload["provenance"]["n_folds"] = len(ordered)
payload["provenance"]["fold_summary"] = {
    "n_neurons": dict(Counter(f["n_neurons"] for f in ordered)),
    "n_train_animals": dict(Counter(f["n_train_animals"] for f in ordered)),
    "windows": dict(Counter(f["n_windows"] for f in ordered)),
    "filled_columns_total": sum(f["filled_columns"] for f in ordered),
    "filled_columns_max": max(f["filled_columns"] for f in ordered),
}
path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
print(json.dumps(payload["provenance"]["fold_summary"], indent=1))

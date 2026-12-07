"""Sensitivity checks for the real-data experiment (used by the statistics audit)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

d = json.loads(Path("artifacts/hsd/real_loocv.json").read_text(encoding="utf-8"))
res = d["results"]
folds = sorted({r["held_out"] for r in res})
fill = {f["held_out"]: f["filled_columns"] for f in d["provenance"]["folds"]}
worst = max(fill, key=fill.get)


def per_animal(model: str, h: str, seed: int | None = None) -> dict[str, float]:
    out = {}
    for f in folds:
        vals = [
            r["scores"][h]["crps"]
            for r in res
            if r["model"] == model and r["held_out"] == f and (seed is None or r["seed"] == seed)
        ]
        if vals:
            out[f] = float(np.mean(vals))
    return out


print(f"worst-fill fold: {worst} ({fill[worst]} filled cells)")
for label, drop in (("all folds", []), (f"excluding {worst}", [worst])):
    keep = [f for f in folds if f not in drop]
    for a, b in (("hsd_full", "pca_var"), ("hsd_full", "persistence"), ("hsd_full", "hsd_noctx")):
        for h in ("1", "5", "10"):
            pa, pb = per_animal(a, h), per_animal(b, h)
            ks = [k for k in keep if k in pa and k in pb]
            delta = float(np.mean([pa[k] - pb[k] for k in ks]))
            wins = sum(1 for k in ks if pa[k] < pb[k])
            print(f"{label:32s} {a} vs {b:12s} h{h:>2}: delta={delta:+.4f} wins={wins}/{len(ks)}")

print("\nper-seed CRPS (hsd_full vs pca_var):")
for seed in (0, 1):
    for h in ("1", "5", "10"):
        pa, pb = per_animal("hsd_full", h, seed), per_animal("pca_var", h, seed)
        ks = sorted(set(pa) & set(pb))
        print(f"  seed={seed} h{h:>2}: hsd={np.mean([pa[k] for k in ks]):.4f} pca={np.mean([pb[k] for k in ks]):.4f}")

print("\nsign test on fold wins (hsd_full < pca_var at h5):")
pa, pb = per_animal("hsd_full", "5"), per_animal("pca_var", "5")
wins = sum(1 for k in folds if pa[k] < pb[k])
n = len(folds)
p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
print(f"  wins={wins}/{n} one-sided p={p:.3g}")

print("\ncoverage by model (median over folds, h5):")
for model in sorted({r["model"] for r in res}):
    cov = [r["scores"]["5"]["coverage_90"] for r in res if r["model"] == model]
    print(f"  {model:12s} median={np.median(cov):.3f} min={min(cov):.3f} max={max(cov):.3f}")

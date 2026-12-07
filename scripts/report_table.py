"""Print the headline table of the real-data LOOCV experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

path = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/hsd/real_loocv.json")
d = json.loads(path.read_text(encoding="utf-8"))
res = d["results"]
folds = sorted({r["held_out"] for r in res})
print(f"folds={len(folds)} fits={len(res)} seeds={d['summary']['n_seeds']} elapsed_s={d['elapsed_seconds']}")
print(f"fold neurons: min={min(f['n_neurons'] for f in d['provenance']['folds'])} "
      f"median={int(np.median([f['n_neurons'] for f in d['provenance']['folds']]))} "
      f"max={max(f['n_neurons'] for f in d['provenance']['folds'])}")
print(f"filled columns total={sum(f['filled_columns'] for f in d['provenance']['folds'])}")
for model, per_h in d["summary"]["by_model"].items():
    cells = " ".join(
        f"h{h}:crps={per_h[h]['crps']:.3f},cov90={per_h[h]['coverage_90']:.2f},r2={per_h[h]['r2']:.3f}"
        for h in ("1", "5", "10")
    )
    print(f"{model:12s} {cells}")
print("deltas vs pca_var:")
for key, val in d["summary"]["deltas_vs_pca_var"].items():
    print(f"  {key:16s} delta={val['delta']:+.4f} ci=[{val['ci_low']:+.4f},{val['ci_high']:+.4f}] p={val['p_two_sided']:.4f}")


def per_animal(model: str, h: str) -> dict[str, float]:
    out = {}
    for f in folds:
        vals = [r["scores"][h]["crps"] for r in res if r["model"] == model and r["held_out"] == f]
        if vals:
            out[f] = float(np.mean(vals))
    return out


print("head-to-head (per-animal mean CRPS):")
for a, b in [
    ("hsd_full", "pca_var"),
    ("hsd_full", "persistence"),
    ("hsd_full", "full_var"),
    ("hsd_full", "hsd_noctx"),
    ("hsd_noctx", "pca_var"),
    ("persistence", "pca_var"),
]:
    for h in ("1", "5", "10"):
        pa, pb = per_animal(a, h), per_animal(b, h)
        keys = sorted(set(pa) & set(pb))
        wins = sum(1 for k in keys if pa[k] < pb[k])
        delta = float(np.mean([pa[k] - pb[k] for k in keys]))
        print(f"  {a:11s} vs {b:12s} h{h:>2}: delta={delta:+.4f} wins={wins}/{len(keys)}")
print("parameters (median):")
for model in sorted({r["model"] for r in res}):
    print(f"  {model:12s} {int(np.median([r['n_parameters'] for r in res if r['model'] == model]))}")
print("training loss (hsd_full, fold mean of last epoch):")
lasts = [r["loss_trace"][-1] for r in res if r["model"] == "hsd_full" and r["loss_trace"]]
print(f"  mean={np.mean(lasts):.4f} min={min(lasts):.4f} max={max(lasts):.4f}")

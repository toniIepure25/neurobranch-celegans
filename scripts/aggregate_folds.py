"""Aggregate per-fold experiment outputs into a single results file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurobranch.hsd.experiment import _summarize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge per-fold LOOCV JSON files")
    parser.add_argument("--folds-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    results: list[dict] = []
    provenance: dict = {}
    animal_ids: list[str] = []
    elapsed = 0.0
    for path in sorted(Path(args.folds_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        results.extend(payload.get("results", []))
        animal_ids.extend(payload.get("provenance", {}).get("animal_ids", []))
        elapsed += float(payload.get("elapsed_seconds", 0.0))
        if not provenance:
            provenance = payload.get("provenance", {})
    if not results:
        raise SystemExit(f"no fold results under {args.folds_dir}")

    animal_ids = sorted({r["held_out"] for r in results})
    summary = _summarize(results, animal_ids)
    summary["aggregated_from_folds"] = len(animal_ids)
    merged = {
        "experiment": "hsd_loocv_real",
        "note": args.note or "cross-animal forecasting on real whole-brain calcium recordings; not a causal claim",
        "provenance": provenance,
        "results": results,
        "summary": summary,
        "elapsed_seconds": round(elapsed, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"merged {len(results)} model-fits over {len(animal_ids)} folds -> {out}")
    for model, per_h in summary["by_model"].items():
        line = ", ".join(
            f"h{h}: crps={per_h[h]['crps']:.3f} cov90={per_h[h]['coverage_90']:.2f} r2={per_h[h]['r2']:.3f}"
            for h in ("1", "5", "10")
        )
        print(f"  {model:12s} {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

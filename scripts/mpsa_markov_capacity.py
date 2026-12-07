"""Capacity-matched Markov contrast (PCA-64 state) appended to the forecasting record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurobranch.mpsa.data import load_manifest

import mpsa_eeg_forecasting as F


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = load_manifest(Path(args.manifest))
    subjects = sorted({e["subject"] for e in manifest["entries"]})
    root = Path(args.data)
    series = {}
    for s in subjects:
        for run in F.RUNS:
            if (root / s / f"{s}{run}.edf").exists():
                series[(s, run)] = F.subject_series(root, s, run, 0.5, 0.25)
    print(f"series for {len(series)} subject-runs")
    block = F.run_markov(series, k_state=64, tag_suffix="_k64")
    out = Path(args.out)
    record = json.loads(out.read_text(encoding="utf-8"))
    record["markov_k64"] = block
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, v in block.items():
        print(f"{name:28s} {v['mean_nmse']:.4f} [{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()

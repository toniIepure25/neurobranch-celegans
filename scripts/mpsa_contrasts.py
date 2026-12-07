"""Paired subject-level contrasts for the EEG forecasting experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurobranch.mpsa.metrics import bootstrap_ci


CONTRASTS = [
    ("A2c_4s", "A0_current"),
    ("A2b_2s", "A0_current"),
    ("A1_0.5s", "A0_current"),
    ("A4_multiscale", "A0_current"),
    ("A2c_4s_k64", "A0_current"),
    ("raw_A2b_2s", "raw_A0"),
    ("A0_current", "P0_persistence"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=".research/neurobranch-mpsa/raw/eeg_forecasting_results.json")
    ap.add_argument("--out", default=".research/neurobranch-mpsa/raw/eeg_forecasting_contrasts.json")
    args = ap.parse_args()
    d = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    out = {"horizons": {}}
    for hname, block in d["horizons"].items():
        rows = {}
        for a, b in CONTRASTS:
            if a not in block or b not in block:
                continue
            pa, pb = block[a]["per_subject"], block[b]["per_subject"]
            subjects = sorted(set(pa) & set(pb))
            diff = np.array([pa[s] - pb[s] for s in subjects])
            rows[f"{a}_minus_{b}"] = {
                "mean_diff": float(diff.mean()),
                "ci95": list(bootstrap_ci(diff)),
                "relative_change": float(diff.mean() / np.mean([pb[s] for s in subjects])),
                "subjects_improved": int(np.sum(diff < 0)),
                "n_subjects": int(len(diff)),
                "per_subject": {s: float(pa[s] - pb[s]) for s in subjects},
            }
        out["horizons"][hname] = rows
    out["markov"] = {}
    for a, b in (("M1_plus1lag", "M0_state"), ("M2_plus3lags", "M0_state"), ("M3_observed_history", "M0_state")):
        if a in d.get("markov", {}) and b in d.get("markov", {}):
            pa, pb = d["markov"][a]["per_subject"], d["markov"][b]["per_subject"]
            subjects = sorted(set(pa) & set(pb))
            diff = np.array([pa[s] - pb[s] for s in subjects])
            out["markov"][f"{a}_minus_{b}"] = {
                "mean_diff": float(diff.mean()),
                "ci95": list(bootstrap_ci(diff)),
                "relative_change": float(diff.mean() / np.mean([pb[s] for s in subjects])),
                "subjects_improved": int(np.sum(diff < 0)),
                "n_subjects": int(len(diff)),
            }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

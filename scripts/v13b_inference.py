"""Recording-level inference for corrected H5 joint scores and coverage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final.inference import (
    cluster_bootstrap_ci,
    equal_recording_mean,
    exact_sign_flip_paired,
    leave_one_recording_out,
)

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-finalization" / "raw"


def main():
    scores = json.load(open(OUT / "corrected_scores.json", encoding="utf-8"))
    cov = json.load(open(ROOT / ".research" / "neurobranch-v13-audit" / "raw" / "coverage_results.json", encoding="utf-8"))
    out = {"schema": "v13b-inference-v1", "statistical_unit": "recording", "n_recordings": 6,
           "models": {}, "coverage": {}}
    rec_energy = {}
    for mid in ("M4", "M5"):
        rows = scores["models"][mid]["scores_h5"]
        by = {}
        for r in rows:
            by.setdefault(r["recording"], []).append(r["energy_fair_64"])
        vals = {k: float(np.mean(v)) for k, v in by.items()}
        rec_energy[mid] = vals
        out["models"][mid] = {
            "equal_recording": equal_recording_mean(vals),
            "bootstrap": cluster_bootstrap_ci(vals),
            "leave_one_out": leave_one_recording_out(vals),
            "window_iid_se_invalid": float(np.std([r["energy_fair_64"] for r in rows], ddof=1) / np.sqrt(len(rows))),
        }
    common = sorted(set(rec_energy["M4"]) & set(rec_energy["M5"]))
    diff = np.array([rec_energy["M5"][k] - rec_energy["M4"][k] for k in common])
    out["paired_M4_vs_M5"] = {
        "differences_M5_minus_M4": {k: float(rec_energy["M5"][k] - rec_energy["M4"][k]) for k in common},
        "sign_flip": exact_sign_flip_paired(diff),
        "interpretation": "descriptive six-recording comparison; a non-significant result is not equivalence",
    }
    for mid in ("M4", "M5"):
        for h in ("5", "20"):
            p = cov["per_recording"][mid][h]
            for metric in ("marginal", "simultaneous", "joint"):
                vals = {k: float(v[metric]) for k, v in p["per_recording"].items()}
                out["coverage"].setdefault(mid, {}).setdefault(h, {})[metric] = {
                    "equal_recording": equal_recording_mean(vals),
                    "bootstrap": cluster_bootstrap_ci(vals),
                }
    (OUT / "inference_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["models"], indent=2)[:2500])


if __name__ == "__main__":
    main()

"""Apply the public CAPT Pearson reduction to the archived H16 Copper forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np


def pearson_by_trial(prediction, target):
    p = np.asarray(prediction, dtype=np.float32)
    y = np.asarray(target, dtype=np.float32)
    scores = []
    for x, z in zip(y, p):
        finite = np.isfinite(x).all(axis=0) & np.isfinite(z).all(axis=0)
        variable = (x.var(axis=0) > 1e-12) & (z.var(axis=0) > 1e-12)
        valid = np.flatnonzero(finite & variable)
        if not len(valid):
            scores.append(None)
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            trial = np.mean([np.corrcoef(x[:, k], z[:, k])[0, 1] for k in valid])
        scores.append(float(trial) if np.isfinite(trial) else None)
    return scores


def run(archive, out):
    strict = archive / "05-transfer/raw/strict_predictions.npz"
    with np.load(strict, allow_pickle=False) as arrays:
        target = arrays["evaluation_target"]
        ids = arrays["evaluation_animal"]
        result = {}
        for name in ("persistence", "raw_C48", "raw_C96", "multiscale_C192"):
            trials = pearson_by_trial(arrays[f"evaluation_{name}"], target)
            rows = {r: [score for score, rec in zip(trials, ids) if rec == r and score is not None]
                    for r in np.unique(ids)}
            sessions = {r: float(np.mean(v)) if v else None for r, v in rows.items()}
            result[name] = {
                "per_session": sessions, "finite_trials": sum(map(len, rows.values())),
                "trial_pooled_pearson": float(np.mean([s for v in rows.values() for s in v])) if any(rows.values()) else None,
                "session_macro_pearson": float(np.mean([s for s in sessions.values() if s is not None]))
                if any(rows.values()) else None,
            }
    data = {"status": "same deposit, different protocol", "input": "05-transfer/raw/strict_predictions.npz",
            "forecast_horizon": 16, "class_targets": 23, "trial_definition": "archived strict forecast windows",
            "metric_source": "https://github.com/TSuXinH/CAPT/blob/bd67a808edcb7e3b5efecbcdd48e6ffb97f7725c/src/capt_hydra/forecasting/losses.py#L125",
            "results": result}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: v["session_macro_pearson"] for k, v in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.archive, args.out)


if __name__ == "__main__":
    main()

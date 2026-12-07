"""Reproduce the strict Copper assay and run frozen follow-up controls."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from neurobranch.evaluation_final import deterministic_panel
from neurobranch.v10.biology import load_baskoylu
from neurobranch.v15 import Split, common_windows
from neurobranch.v15.features import feature_tensor
from neurobranch.v15.models import _ridge


def load_assay(archive):
    baseline = json.loads((archive / "CURRENT_PERFORMANCE_MATRIX.json").read_text(encoding="utf-8"))
    groups = baseline["split"]
    train, val, test = [groups[k] for k in ("train", "val", "evaluation")]
    raw, _, labels = load_baskoylu(scale="none", ids=train + val + test)
    if labels != baseline["dataset"]["panel"]:
        raise ValueError("fixed Copper assay differs from archived class panel")
    training = np.concatenate([raw[rec] for rec in train])
    center, sd = training.mean(axis=0), training.std(axis=0) + 1e-8
    traces = {r: SimpleNamespace(Y=(data - center) / sd) for r, data in raw.items()}
    split = Split(traces, train, val, test, baseline["dataset"])
    windows = {name: common_windows(split, records, 192, 16)
               for name, records in (("train", train), ("validation", val), ("evaluation", test))}
    source = archive / "05-transfer/raw/strict_predictions.npz"
    with np.load(source, allow_pickle=False) as frozen:
        np.testing.assert_array_equal(center, frozen["normalization_center"])
        np.testing.assert_array_equal(sd, frozen["normalization_sd"])
        predictions = {}
        for name in ("validation", "evaluation"):
            part = windows[name]
            np.testing.assert_array_equal(part.y, frozen[f"{name}_target"])
            np.testing.assert_array_equal(part.origins, frozen[f"{name}_origin"])
            np.testing.assert_array_equal(part.recordings, frozen[f"{name}_animal"])
            predictions[name] = {k: frozen[f"{name}_{k}"] for k in
                                 ("persistence", "raw_C48", "raw_C96", "multiscale_C192")}
    return labels, windows, predictions


def memory_bank(x, name):
    recent = x[:, -1:, :]
    if name == "multiscale_C192":
        return feature_tensor(x, "multiscale")
    if name == "multiscale_C48":
        base = feature_tensor(x[:, -48:, :], "multiscale")
        additional = [x[:, -width:, :].mean(axis=1, keepdims=True) - recent for width in (3, 5, 6, 12, 24)]
        return np.concatenate([base, *additional], axis=1)
    lags = np.arange(1, 20) if name == "recent19" else np.arange(10, 191, 10)
    return x[:, -1-lags, :] - recent


def design(x, name):
    bank = memory_bank(x, name)
    return bank.transpose(0, 2, 1).reshape(-1, bank.shape[1])


def paired_relative(base, new, seed=19248):
    draws = np.random.default_rng(seed).integers(len(base), size=(10000, len(base)))
    widths = 1 - new[draws].mean(axis=1) / base[draws].mean(axis=1)
    return {
        "relative_improvement": float(1 - new.mean() / base.mean()),
        "bootstrap_95": np.quantile(widths, [.025, .975]).tolist(),
        "leave_one_recording_out": [float(1 - np.delete(new, i).mean() / np.delete(base, i).mean())
                                     for i in range(len(base))],
    }


def memory(archive, out):
    start, cpu = time.monotonic(), time.process_time()
    _, windows, predictions = load_assay(archive)
    train = windows["train"]
    residual = (train.y - train.x[:, -1:, :]).transpose(0, 2, 1).reshape(-1, train.y.shape[1])
    arrays = {}
    settings = {}
    for bank in ("multiscale_C48", "multiscale_C192", "recent19", "spaced19"):
        x = design(train.x, bank)
        if x.shape[1] != 19 or not np.all(x.std(axis=0) > 0):
            raise ValueError(f"{bank} does not have 19 active features")
        for alpha in (1, 10):
            name = f"{bank}_alpha{alpha}"
            settings[name] = {"bank": bank, "penalty": alpha, "features": 19,
                              "forecast_coefficients_including_intercept": 19 * 16 + 16,
                              "training_windows": len(train.y), "training_window_class_rows": len(x)}
            fit = _ridge(x, residual, alpha)
            arrays.update({f"{name}_{k}": a for k, a in zip(("weights", "center", "scale", "bias"), fit)})
            weights, center, scale, bias = fit
            for name_split, candidates in predictions.items():
                part = windows[name_split]
                pred = ((design(part.x, bank) - center) / scale) @ weights + bias
                p = pred.reshape(len(part.y), part.y.shape[2], part.y.shape[1]).transpose(0, 2, 1) + part.x[:, -1:]
                if name == "multiscale_C192_alpha10":
                    np.testing.assert_allclose(p, candidates["multiscale_C192"], rtol=1e-12, atol=1e-12)
                    continue
                candidates[name] = p
    scores = {}
    for name, candidates in predictions.items():
        part = windows[name]
        ref = candidates["persistence"]
        rows = {}
        for model, p in candidates.items():
            residual = (p - part.y)**2
            rows[model] = {
                **deterministic_panel(p, part.y, ref),
                "per_animal_mse": {str(r): float(residual[part.recordings == r].mean())
                                   for r in np.unique(part.recordings)},
            }
            arrays[f"{name}_{model}"] = p
        arrays.update({f"{name}_target": part.y, f"{name}_origin": part.origins,
                       f"{name}_recordings": part.recordings, f"{name}_mask": np.ones_like(part.y, bool)})
        scores[name] = rows
    evaluation = scores["evaluation"]
    base = np.asarray(list(evaluation["multiscale_C48_alpha10"]["per_animal_mse"].values()))
    new = np.asarray(list(evaluation["multiscale_C192"]["per_animal_mse"].values()))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "memory_arrays.npz", **arrays)
    data = {"schema": "apa-matched-memory-01", "metric": "v14-eval-1", "config": settings, "scores": scores,
            "c192_vs_matched_c48_alpha10": paired_relative(base, new),
            "runtime": {"wall_seconds": time.monotonic() - start, "process_cpu_seconds": time.process_time() - cpu}}
    (out / "memory_results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: round(v["mse"], 6) for k, v in evaluation.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    memory(args.archive, args.out)


if __name__ == "__main__":
    main()

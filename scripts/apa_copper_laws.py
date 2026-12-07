"""Fit the matched H5 covariance factorial on the APA Copper point forecasts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2, norm

from neurobranch.evaluation_final import (
    EvaluationSpec, MetricRequest, pit_summary, variogram_pairs, variogram_score_empirical,
)
from neurobranch.evaluation_final.benchmark import run_benchmark_case
from neurobranch.v15 import common_windows, load_split


def activity(windows):
    return np.abs(np.diff(windows.x, axis=1)).mean(axis=1)


def fit_scales(residual, state):
    squared = residual**2
    pooled = np.maximum(squared.mean(axis=0), 1e-12)
    rows = []
    for level in (False, True):
        chosen = state[:, None, :] == level
        moments = (np.where(chosen, squared, 0).sum(axis=0) + 50 * pooled) / (chosen.sum(axis=0) + 50)
        rows.append(np.clip(np.sqrt(moments / pooled), .5, 2))
    return np.stack(rows)


def apply_scales(scales, state):
    horizon, channels = scales.shape[1:]
    return scales[state.astype(int)[:, None, :], np.arange(horizon)[None, :, None], np.arange(channels)]


def aggregate(values, recordings):
    by_recording = {
        str(rec): {key: float(item[recordings == rec].mean()) for key, item in values.items()}
        for rec in np.unique(recordings)
    }
    return {
        "equal_recording": {key: float(np.mean([item[key] for item in by_recording.values()])) for key in values},
        "per_recording": by_recording,
    }


def evaluate(target, mean, scale, base_chol, base_sd, innovations, pairs, recording, origins, name):
    n, horizon, channels = target.shape
    dimension = horizon * channels
    sd = scale * base_sd.reshape(horizon, channels)
    z = (target - mean) / sd
    correct_scale = (target - mean) / scale
    whitened = solve_triangular(base_chol, correct_scale.reshape(n, -1).T, lower=True).T
    mahalanobis = np.sum(whitened**2, axis=1)
    log_det_half = np.log(np.diag(base_chol)).sum() + np.log(scale).sum(axis=(1, 2))
    metrics = {
        "joint_nll": .5 * (dimension * np.log(2 * np.pi) + mahalanobis) + log_det_half,
        "marginal_crps": (sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean(axis=(1, 2)),
        "marginal_90": (np.abs(z) <= norm.ppf(.95)).mean(axis=(1, 2)),
        "simultaneous_90_sidak": (np.abs(z) <= norm.ppf((1 + .9**(1 / dimension)) / 2)).all(axis=(1, 2)),
        "joint_90_ellipsoid": mahalanobis <= chi2.ppf(.9, dimension),
        "marginal_width_90": 2 * norm.ppf(.95) * sd.mean(axis=(1, 2)),
    }
    scores = {"fair_energy_64": [], **{f"variogram_{kind}": [] for kind in pairs}}
    for i in range(n):
        draws = mean[i] + scale[i] * innovations[i]
        spec = EvaluationSpec(
            name, "baskoylu-flavell-2026", str(recording[i]), "recording", "conditional",
            "causal matched local or neighbor mean; fixed or activity-conditioned covariance",
            int(origins[i]), 48, horizon, "23 neuron-class means", "joint_gaussian",
            "prefix-z-scored fluorescence", "time-major", "none", "fair", "equal recording", 31203,
        )
        request = MetricRequest("joint_trajectory_energy_fair", "joint", "joint_trajectory", "none")
        scores["fair_energy_64"].append(run_benchmark_case(spec, request, draws, target[i]))
        for kind, pair_set in pairs.items():
            scores[f"variogram_{kind}"].append(variogram_score_empirical(draws, target[i], pair_set))
    metrics.update({key: np.asarray(value) for key, value in scores.items()})
    return {**aggregate(metrics, recording), "pit": pit_summary(norm.cdf(z).ravel())}, metrics


def run(point_path, out):
    start, cpu = time.monotonic(), time.process_time()
    split = load_split()
    windows = [common_windows(split, groups, 9, 16) for groups in (split.train, split.val, split.test)]
    local_activity = [activity(part) for part in windows]
    n_neurons = local_activity[0].shape[1]
    global_activity = [np.broadcast_to(item.mean(axis=1, keepdims=True), item.shape) for item in local_activity]
    states = {}
    for name, levels in (("local", local_activity), ("population", global_activity)):
        threshold = np.median(levels[0], axis=0)
        states[name] = (levels[1] > threshold, levels[2] > threshold, threshold)
    with np.load(point_path, allow_pickle=False) as arrays:
        for partition, part in zip(("validation", "evaluation"), windows[1:]):
            np.testing.assert_array_equal(part.y, arrays[f"{partition}_target"])
            np.testing.assert_array_equal(part.recordings, arrays[f"{partition}_recording"])
            np.testing.assert_array_equal(part.origins, arrays[f"{partition}_origin"])
        target = arrays["evaluation_target"][:, :5]
        origins, recording = arrays["evaluation_origin"], arrays["evaluation_recording"]
        means = {k: arrays[f"evaluation_pred_{k}"][:, :5] for k in ("local", "neighbor")}
        residual = (arrays["validation_target"] - arrays["validation_pred_local"])[:, :5]
    horizon = target.shape[1]
    dimension = horizon * n_neurons
    covariance = np.cov(residual.reshape(len(residual), dimension), rowvar=False)
    covariance = .8 * covariance + .2 * np.diag(np.diag(covariance)) + 1e-6 * np.eye(dimension)
    chol = np.linalg.cholesky(covariance)
    rng = np.random.default_rng(31203)
    innovations = (rng.standard_normal((len(target), 64, dimension)) @ chol.T).reshape(
        len(target), 64, horizon, n_neurons
    )
    pairs = {kind: variogram_pairs(horizon, n_neurons, kind, max_pairs=500)
             for kind in ("temporal", "spatial", "spatiotemporal")}
    saved = {"target": target, "recording": recording, "origin": origins, "base_covariance": covariance,
             "target_absolute": 320 + origins[:, None] + np.arange(horizon), "mask": np.ones_like(target, dtype=bool),
             **{f"mean_{key}": val for key, val in means.items()}}
    scaling = {"fixed": np.ones_like(target)}
    for name, (val_state, test_state, threshold) in states.items():
        fitted = fit_scales(residual, val_state)
        scaling[name] = apply_scales(fitted, test_state)
        saved[f"threshold_{name}"] = threshold
        saved[f"scales_{name}"] = fitted
        saved[f"eval_state_{name}"] = test_state
    results = {}
    for mean_name, law in (("local", "fixed"), ("neighbor", "fixed"), ("local", "population"),
                           ("neighbor", "population"), ("local", "local")):
        key = f"{mean_name}_mean_{law}_law"
        result, metrics = evaluate(target, means[mean_name], scaling[law], chol, np.sqrt(np.diag(covariance)),
                                   innovations, pairs, recording, origins, key)
        results[key] = result
        saved.update({f"{key}_{name}": val for name, val in metrics.items()})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "copper_laws.npz", **saved)
    payload = {"schema": "apa-copper-laws-01", "metric_version": "v14-eval-1", "seed": 31203,
               "n_windows": len(target), "scores": results, "runtime": {"wall_seconds": time.monotonic() - start,
                                                                       "process_cpu_seconds": time.process_time() - cpu}}
    (out / "copper_laws.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: {m: v["equal_recording"][m] for m in ("fair_energy_64", "joint_nll")} for k, v in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-array", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.point_array, args.out)


if __name__ == "__main__":
    main()

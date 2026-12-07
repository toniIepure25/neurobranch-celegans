"""Package and replay the selected Copper law without statistical refitting."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import chi2, norm

from apa_followup_copper import load_assay, memory_bank
from neurobranch.apa.distribution import GaussianMixture
from neurobranch.apa.metrics import point_panel
from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.evaluation_final.scores import pit_summary

STRICT = "05-transfer/raw/strict_predictions.npz"
BIO = "08-distributional-followup/raw/biology/bio_laws.npz"
MEMORY = "08-distributional-followup/raw/memory/memory_arrays.npz"
ARTIFACT = "09-benchmark-unlock/raw/frozen_copper_c192.npz"
SEED = 43911


def build(archive, dest):
    labels, windows, _ = load_assay(archive)
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite the frozen parameters: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (np.load(archive / STRICT, allow_pickle=False) as strict,
          np.load(archive / BIO, allow_pickle=False) as bio,
          np.load(archive / MEMORY, allow_pickle=False) as memory):
        activity = np.abs(np.diff(windows["train"].x[:, -9:, :8], axis=1)).mean(axis=1)
        params = {
            "labels": np.asarray(labels),
            "normalization_center": strict["normalization_center"],
            "normalization_sd": strict["normalization_sd"],
            "mean_feature_center": strict["multiscale_C192_xm"],
            "mean_feature_scale": strict["multiscale_C192_xs"],
            "mean_weights": strict["multiscale_C192_W"],
            "mean_intercept": strict["multiscale_C192_ym"],
            "activity_threshold": np.median(activity, axis=0),
            "variance_scale_bank": bio["own_coordinate_scale_fit"],
            "fixed_correlation": bio["local_ownV_staticD_corr_bank"][0],
        }
        for field in ("weights", "center", "scale", "bias"):
            params[f"matched_C48_{field}"] = memory[f"multiscale_C48_alpha10_{field}"]
    np.savez_compressed(dest, **params)


def read_parameters(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def normalized_input(raw, labels, params):
    panel = params["labels"]
    labels = np.asarray(labels)
    if np.array_equal(labels, panel):
        used = slice(None)
    elif np.array_equal(labels, panel[:8]):
        used = slice(8)
    else:
        raise ValueError("input labels must match the ordered 23-class or eight-class frozen panel")
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 3 or raw.shape[1:] != (192, len(labels)) or not np.isfinite(raw).all():
        raise ValueError("history must be finite [windows,192,classes] in raw fluorescence units")
    return (raw - params["normalization_center"][used]) / params["normalization_sd"][used]


def forecast(x, params, short=False):
    if short:
        bank = memory_bank(x, "multiscale_C48")
        center, scale, w, bias = [params[f"matched_C48_{k}"] for k in ("center", "scale", "weights", "bias")]
    else:
        bank = memory_bank(x, "multiscale_C192")
        center, scale, w, bias = [params[f"mean_{k}"] for k in ("feature_center", "feature_scale", "weights", "intercept")]
    n, _, classes = bank.shape
    design = bank.transpose(0, 2, 1).reshape(-1, w.shape[0])
    prediction = ((design - center) / scale) @ w + bias
    return prediction.reshape(n, classes, w.shape[1]).transpose(0, 2, 1) + x[:, -1:, :]


def law_arrays(x, means, params):
    activity = np.abs(np.diff(x[:, -9:, :8], axis=1)).mean(axis=1)
    state = np.tile(activity > params["activity_threshold"], (1, 4))
    scale = params["variance_scale_bank"][state.astype(int), np.arange(32)]
    central = means[:, :4, :8].reshape(len(means), -1)
    cov = scale[:, :, None] * params["fixed_correlation"] * scale[:, None, :]
    return central, scale, cov, state


def performance(part, pred, central, scale, corr):
    target = part.y[:, :4, :8].reshape(len(part.y), -1)
    spec = EvaluationSpec(
        "Copper local freeze", "doi:10.5061/dryad.w9ghx3g4v", "six archived sessions",
        "animal", "conditional", "192 local history frames per class, training-only transforms",
        192, 192, 16, "23 class means", "deterministic", "training-scaled fluorescence",
        "time-major", "none", "fair", "equal animals after origin/class averaging", SEED,
    )
    persistence = np.broadcast_to(part.x[:, -1:], part.y.shape)
    point = point_panel(spec, pred, part.y, persistence)
    joint = GaussianMixture.normal(central, scale, corr).score(target, 4, 8, SEED)
    chol = np.linalg.cholesky(corr)
    z = (target - central) / scale
    squared = (np.linalg.solve(chol, z.T).T**2).sum(axis=1)
    # Independently solve the correlation system rather than reconstruct every covariance.
    nll = .5 * (target.shape[1] * np.log(2 * np.pi) + squared) + np.log(scale).sum(axis=1)
    nll += np.log(np.diag(chol)).sum()
    np.testing.assert_allclose(nll, joint["joint_nll"], rtol=1e-12, atol=1e-12)
    joint["marginal_90_coverage"] = np.abs(z) <= norm.ppf(.95)
    joint["ellipsoid_90_coverage"] = squared <= chi2.ppf(.9, target.shape[1])
    joint["width_90"] = 2 * norm.ppf(.95) * scale
    joint["pit"] = norm.cdf(z)
    by_animal = {}
    for rec in np.unique(part.recordings):
        mask = part.recordings == rec
        by_animal[rec] = {key: float(item[mask].mean()) for key, item in joint.items()}
        by_animal[rec]["point_H16_mse"] = float(np.mean((pred[mask] - part.y[mask])**2))
    redraw = np.random.default_rng(94501).integers(len(by_animal), size=(10000, len(by_animal)))
    keys = list(by_animal.values())[0]
    paired = {key: np.asarray([row[key] for row in by_animal.values()]) for key in keys}
    return {
        "point": point, "point_specification": spec.to_dict(),
        "law_aggregation": "equal animal means and identical origin counts per animal",
        "law_H4": {key: float(value.mean()) for key, value in paired.items() if key != "point_H16_mse"},
        "law_per_animal": by_animal,
        "law_descriptive_cluster_bootstrap_95": {
            key: np.quantile(values[redraw].mean(axis=1), [.025, .975]).tolist() for key, values in paired.items()
        },
        "pit_H4": pit_summary(joint["pit"].ravel()),
    }


def digest(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def replay(archive, artifact, out):
    wall, cpu = time.monotonic(), time.process_time()
    labels, windows, archived_means = load_assay(archive)
    params = read_parameters(artifact)
    np.testing.assert_array_equal(labels, params["labels"])
    out.mkdir(parents=True, exist_ok=True)
    diffs = {}
    with (np.load(archive / BIO, allow_pickle=False) as bio, np.load(archive / MEMORY, allow_pickle=False) as memory):
        arrays = {}
        for part_name in ("validation", "evaluation"):
            part = windows[part_name]
            started = time.perf_counter()
            pred = forecast(part.x, params)
            central, scale, cov, state = law_arrays(part.x, pred, params)
            elapsed = time.perf_counter() - started
            other_mean = bio["calibration_mean" if part_name == "validation" else "local_ownV_staticD_mean"]
            other_scale = bio["calibration_scale" if part_name == "validation" else "local_ownV_staticD_scale"]
            short = forecast(part.x, params, short=True)
            archived = {
                "point": (pred, archived_means[part_name]["multiscale_C192"]),
                "matched_C48": (short, memory[f"{part_name}_multiscale_C48_alpha10"]),
                "joint_mean": (central, other_mean),
                "joint_scale": (scale, other_scale),
                "joint_covariance": (cov, other_scale[:, :, None] * params["fixed_correlation"] * other_scale[:, None]),
            }
            for name, (actual, expected) in archived.items():
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                diffs[f"{part_name}_{name}"] = {"max_absolute": float(np.max(np.abs(actual - expected))),
                                               "bitwise_equal": bool(np.array_equal(actual, expected))}
            arrays.update({f"{part_name}_{name}": val for name, val in {
                "point": pred, "matched_C48": short, "target": part.y,
                "joint_mean": central, "joint_scale": scale, "joint_covariance": cov, "joint_regime": state,
                "origins_segment": part.origins, "absolute_target_indices": 320 + part.origins[:, None] + np.arange(16),
                "observed_target_mask": np.ones_like(part.y, dtype=bool), "animals": part.recordings,
            }.items()})
            diffs[f"{part_name}_batched_inference_wall_seconds"] = elapsed
    np.savez_compressed(out / "frozen_replay_predictions.npz", **arrays)
    result = performance(windows["evaluation"], pred, central, scale, params["fixed_correlation"])
    job = "08-distributional-followup/raw/biology/bio_dependence.json"
    archived = json.loads((archive / job).read_text(encoding="utf-8"))["score"]["local_ownV_staticD"]["equal_recording"]
    for key in ("joint_nll", "crps", "fair_energy", "temporal_variogram", "spatial_variogram", "spatiotemporal_variogram"):
        np.testing.assert_allclose(result["law_H4"][key], archived[key], rtol=1e-12, atol=1e-12)
    result.update({
        "replay_differences": diffs, "artifact_sha256": digest(artifact),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform()},
        "runtime": {"wall_seconds": time.monotonic()-wall, "process_cpu_seconds": time.process_time()-cpu},
    })
    (out / "frozen_replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["point"]["mse"], result["law_H4"]["joint_nll"], max(v["max_absolute"] for v in diffs.values()
                                                                     if isinstance(v, dict)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--build", action="store_true", help="Extract parameters once from the archived studies.")
    parser.add_argument("--input", type=Path, help="Predict from numeric raw-history NPZ with history and labels arrays.")
    args = parser.parse_args()
    artifact = args.archive / ARTIFACT
    if args.build:
        build(args.archive, artifact)
    if args.input:
        params = read_parameters(artifact)
        with np.load(args.input, allow_pickle=False) as trials:
            x = normalized_input(trials["history"], trials["labels"], params)
        point = forecast(x, params)
        mean, sd, cov, state = law_arrays(x, point, params)
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / "predictions.npz", point=point, joint_mean=mean, scale=sd,
                            covariance=cov, regime=state)
    else:
        replay(args.archive, artifact, args.out)


if __name__ == "__main__":
    main()

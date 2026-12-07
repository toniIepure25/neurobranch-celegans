"""Frozen, custodian-run Copper confirmation. The check command uses synthetic input only."""

import argparse
import json
import platform
import re
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import t

from apa_freeze_biological import ARTIFACT, digest, forecast, law_arrays, normalized_input, read_parameters

REGISTRY = "09-benchmark-unlock/FROZEN_BIOLOGICAL_MODEL_REGISTRY.json"
SCHEMA = "apa-copper-confirmation-v1"
ORIGINS = np.arange(512, 1585, 16)
MIN_ORIGINS = 54
MIN_REDUCTION = .02
BOOTSTRAP_SEED = 94501


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_frozen(archive):
    registry = load_json(archive / REGISTRY)
    artifact = archive / ARTIFACT
    model_hash = digest(artifact)
    if model_hash != registry["checkpoint"]["sha256"]:
        raise ValueError("frozen parameter digest does not match the model registry")
    params = read_parameters(artifact)
    for key, spec in registry["checkpoint"]["arrays"].items():
        values = params[key]
        if values.shape != tuple(spec["shape"]) or values.dtype != np.dtype(spec["dtype"]):
            raise ValueError(f"frozen parameter shape or dtype mismatch: {key}")
        if values.dtype.kind != "U" and not np.isfinite(values).all():
            raise ValueError(f"nonfinite frozen parameter: {key}")
    np.testing.assert_array_equal(params["labels"], registry["dataset"]["class_order"])
    if any(registry["population_components"].values()):
        raise ValueError("all population components must be disabled")
    return params, model_hash


def paired_forecasts(history, labels, params):
    np.testing.assert_array_equal(labels, params["labels"], err_msg="expected the ordered 23-class panel")
    x = normalized_input(history, labels, params)
    return forecast(x, params), forecast(x[:, -48:, :], params, short=True)


def check(archive):
    params, model_hash = load_frozen(archive)
    rng = np.random.default_rng(94501)
    history = rng.normal(size=(3, 192, 23)) * params["normalization_sd"] + params["normalization_center"]
    labels = params["labels"]
    long, short = paired_forecasts(history, labels, params)
    changed = history.copy()
    changed[:, :144] += 3 * params["normalization_sd"]
    changed_long, changed_short = paired_forecasts(changed, labels, params)
    np.testing.assert_array_equal(short, changed_short)
    if np.array_equal(long, changed_long):
        raise ValueError("fixture must exercise long-only predictors")
    np.testing.assert_array_equal(long, paired_forecasts(history, labels, params)[0])
    x = normalized_input(history, labels, params)
    mean, scale, cov, _ = law_arrays(x, long, params)
    np.linalg.cholesky(cov)
    np.testing.assert_allclose(np.diagonal(cov, axis1=1, axis2=2), scale ** 2, atol=1e-14, rtol=1e-14)
    return {
        "schema": SCHEMA, "status": "passed", "fixture": "three seeded synthetic history windows only",
        "frozen_sha256": model_hash, "point_C192_shape": list(long.shape), "point_C48_shape": list(short.shape),
        "H4_mean_shape": list(mean.shape), "H4_covariance_shape": list(cov.shape),
        "C48_unchanged_when_older_history_changes": True, "C192_changes": True,
        "C192_exact_repeat": True, "H4_covariance_positive_definite_and_diagonal_checked": True,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }


def load_lock(path):
    lock = load_json(path)
    if lock["schema"] != SCHEMA or type(lock["target_analyzable"]) is not int or lock["target_analyzable"] < 3:
        raise ValueError("invalid confirmation schema or planned animal count")
    for key in ("histories_sha256", "targets_sha256", "eligibility_manifest_sha256", "model_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", lock[key]):
            raise ValueError(f"invalid SHA-256 in lock: {key}")
    return lock


def validate_rows(animals, origins):
    if animals.ndim != 1 or animals.dtype.kind != "U" or not all(animals) or len(animals) == 0:
        raise ValueError("expected nonempty pseudonymous string animal IDs")
    if origins.shape != animals.shape or origins.dtype.kind not in "iu" or not np.isin(origins, ORIGINS).all():
        raise ValueError("origins must be on the frozen 68-origin grid")
    if len(set(zip(animals, origins))) != len(animals):
        raise ValueError("duplicate animal-origin pairs")
    _, counts = np.unique(animals, return_counts=True)
    if len(counts) < 3 or np.any(counts < MIN_ORIGINS):
        raise ValueError("analysis requires at least three eligible animals with at least 54 origins each")


def predict(archive, lock_path, eligibility, histories, out):
    lock = load_lock(lock_path)
    params, model_hash = load_frozen(archive)
    if model_hash != lock["model_sha256"] or digest(histories) != lock["histories_sha256"]:
        raise ValueError("model or history hash differs from the frozen lock")
    if digest(eligibility) != lock["eligibility_manifest_sha256"]:
        raise ValueError("eligibility manifest hash differs from the frozen lock")
    included = load_json(eligibility)["included_animals"]
    with np.load(histories, allow_pickle=False) as data:
        if set(data.files) != {"animal", "origins", "labels", "history"}:
            raise ValueError("history package must contain only the declared identifiers, labels and histories")
        animals, origins, labels = data["animal"], data["origins"], data["labels"]
        validate_rows(animals, origins)
        roster = [row["animal"] for row in included]
        locked_rows = {(row["animal"], origin) for row in included for origin in row["origins"]}
        if (len(roster) != len(set(roster)) or sum(len(row["origins"]) for row in included) != len(locked_rows)
                or set(zip(animals, origins)) != locked_rows):
            raise ValueError("history rows disagree with the locked eligibility roster and origins")
        history = data["history"]
        if len(history) != len(animals):
            raise ValueError("history and identifier row counts differ")
        long, short = paired_forecasts(history, labels, params)
    with out.open("xb") as stream:
        np.savez_compressed(stream, animal=animals, origins=origins, labels=labels, point_C192=long,
                            point_C48=short, lock_sha256=digest(lock_path), model_sha256=model_hash)


def summarize(d):
    n = len(d)
    effect = float(d.mean())
    width = t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    lower, upper = effect - width, effect + width
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(10000, n))
    return {
        "mean_log_ratio": effect, "log_ratio_ci95": [float(lower), float(upper)],
        "geometric_reduction": float(-np.expm1(-effect)),
        "geometric_reduction_ci95": (-np.expm1(-np.array([lower, upper]))).tolist(),
        "animal_bootstrap_reduction_ci95": (-np.expm1(-np.quantile(d[draws].mean(axis=1), [.025, .975]))).tolist(),
        "leave_one_animal_out_geometric_reduction": (-np.expm1(-(d.sum() - d) / (n - 1))).tolist(),
        "positive_and_material": bool(lower > 0 and effect >= -np.log1p(-MIN_REDUCTION)),
    }


def analyze(archive, lock_path, predictions, targets, release_path):
    lock = load_lock(lock_path)
    release = load_json(release_path)
    lock_hash = digest(lock_path)
    if (release.get("schema") != SCHEMA or release.get("authorized") is not True
            or not all(isinstance(release.get(k), str) and release[k].strip() for k in ("custodian", "owner_approval"))
            or release.get("lock_sha256") != lock_hash or release.get("predictions_sha256") != digest(predictions)
            or release.get("targets_sha256") != lock["targets_sha256"]):
        raise ValueError("a separate authorized release binding lock, predictions and targets is required")
    if digest(targets) != lock["targets_sha256"]:
        raise ValueError("target package hash differs from the frozen lock")
    params, model_hash = load_frozen(archive)
    with np.load(predictions, allow_pickle=False) as pred, np.load(targets, allow_pickle=False) as truth:
        if (str(pred["lock_sha256"]) != lock_hash or str(pred["model_sha256"]) != model_hash
                or lock["model_sha256"] != model_hash):
            raise ValueError("prediction provenance differs from the frozen lock")
        if set(truth.files) != {"animal", "origins", "labels", "target"}:
            raise ValueError("unexpected target package schema")
        for key in ("animal", "origins", "labels"):
            np.testing.assert_array_equal(pred[key], truth[key], err_msg=f"target/prediction mismatch: {key}")
        animals, origins = pred["animal"], pred["origins"]
        validate_rows(animals, origins)
        np.testing.assert_array_equal(pred["labels"], params["labels"])
        raw = truth["target"]
        expects = (len(animals), 16, 23)
        if raw.shape != expects or not np.isfinite(raw).all():
            raise ValueError("every selected origin requires a complete finite H16 target on the common panel")
        target = (raw - params["normalization_center"]) / params["normalization_sd"]
        forecasts = [pred[f"point_C{context}"] for context in (48, 192)]
        if any(f.shape != expects or not np.isfinite(f).all() for f in forecasts):
            raise ValueError("invalid frozen forecast shape or values")
        squared = np.stack([(f - target) ** 2 for f in forecasts])
    by_animal = []
    for animal in np.unique(animals):
        keep = animals == animal
        mse48, mse192 = squared[:, keep].mean(axis=(1, 2, 3))
        if min(mse48, mse192) <= 0 or not np.isfinite([mse48, mse192]).all():
            raise ValueError("paired log ratio is undefined for nonfinite or zero MSE; record a deviation")
        by_animal.append({"animal": str(animal), "origin_count": int(keep.sum()), "mse_C48": float(mse48),
                          "mse_C192": float(mse192), "log_ratio": float(np.log(mse48) - np.log(mse192))})
    n = len(by_animal)
    result = summarize(np.array([row["log_ratio"] for row in by_animal]))
    result.update({"schema": SCHEMA, "lock_sha256": lock_hash, "release_sha256": digest(release_path),
                   "target_analyzable": lock["target_analyzable"], "n": n, "animals": by_animal,
                   "absolute_equal_animal_mse": {key: float(np.mean([row[key] for row in by_animal]))
                                                 for key in ("mse_C48", "mse_C192")},
                   "passes_statistical_gate": n >= lock["target_analyzable"] and result["positive_and_material"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    readiness = commands.add_parser("check", help="execute the frozen models on a synthetic fixture only")
    readiness.add_argument("--out", required=True, type=Path)
    prediction = commands.add_parser("predict", help="custodian only, after cohort and procedures are approved")
    scoring = commands.add_parser("analyze", help="requires a separately authorized outcome release")
    for command in (prediction, scoring):
        command.add_argument("--lock", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
    prediction.add_argument("--histories", required=True, type=Path)
    prediction.add_argument("--eligibility", required=True, type=Path)
    scoring.add_argument("--predictions", required=True, type=Path)
    scoring.add_argument("--targets", required=True, type=Path)
    scoring.add_argument("--release", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "check":
        write_json(args.out, check(args.archive))
    elif args.command == "predict":
        predict(args.archive, args.lock, args.eligibility, args.histories, args.out)
    else:
        write_json(args.out, analyze(args.archive, args.lock, args.predictions, args.targets, args.release))


if __name__ == "__main__":
    main()

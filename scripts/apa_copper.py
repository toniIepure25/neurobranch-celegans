"""Fit the frozen APA Copper Boundary exploratory protocol."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.v14.evaluate import final_deterministic
from neurobranch.v14.models import RidgeNLinear
from neurobranch.v15 import DirectRidge, FrozenNLinear, Persistence, common_windows, load_split
from neurobranch.v15 import subset, v14_full_windows

LAGS = (1, 4, 8, 16, 32)
WIDTHS = (4, 16)


def cut(windows, context):
    return replace(windows, x=windows.x[:, -context:, :])


def groups(training, rng):
    correlations = np.abs(np.corrcoef(np.diff(training.x[:, -16:], axis=1).reshape(-1, training.x.shape[2]).T))
    np.fill_diagonal(correlations, -np.inf)
    return {
        "neighbor": np.argsort(-correlations, axis=1, kind="stable")[:, :4],
        "global": np.stack([np.delete(np.arange(len(correlations)), i) for i in range(len(correlations))]),
        "random_group": np.stack([rng.choice(np.delete(np.arange(len(correlations)), i), 4, replace=False)
                                  for i in range(len(correlations))]),
    }


def features(windows, selected, delay=0):
    return np.stack([
        (windows.x[:, -lag-delay, :] - windows.x[:, -lag-delay-width, :])[:, selected].mean(axis=-1) / width
        for width in WIDTHS for lag in LAGS
    ], axis=-1)


def fit_residual(features_train, residual):
    scale = np.maximum(features_train.std(axis=0), 1e-8)
    x = (features_train / scale).transpose(1, 0, 2)
    y = residual.transpose(2, 0, 1)
    xt = x.transpose(0, 2, 1)
    coefficient = np.linalg.solve(xt @ x + 20 * np.eye(x.shape[-1]), xt @ y)
    return coefficient, scale


def add_residual(local, features_eval, coefficient, scale):
    correction = (features_eval / scale).transpose(1, 0, 2) @ coefficient
    return local + correction.transpose(1, 2, 0)


def regime(windows):
    return np.abs(np.diff(windows.x[:, -9:], axis=1)).mean(axis=1)


def paired_relative(base, new, rng):
    n = len(base)
    draws = rng.integers(n, size=(10000, n))
    return {
        "relative_improvement": float(1 - new.mean() / base.mean()),
        "paired_relative_bootstrap_95": np.quantile(
            1 - new[draws].mean(axis=1) / base[draws].mean(axis=1), [.025, .975]
        ).tolist(),
        "leave_one_recording_out_relative": [float(1 - np.delete(new, i).mean() / np.delete(base, i).mean())
                                              for i in range(n)],
        "per_recording_difference_local_minus_new": (base - new).tolist(),
    }


def execute(parameters, out):
    started, cpu_started = time.monotonic(), time.process_time()
    split = load_split(2027)
    train, val, test = [common_windows(split, records, 192, 16) for records in (split.train, split.val, split.test)]
    full_train = v14_full_windows(split, split.train, 48, 16)
    reference = Persistence()
    protected = FrozenNLinear(parameters).fit(full_train)
    predictions = {
        "validation": {"local": protected.predict(cut(val, 48)), "persistence": reference.predict(val)},
        "evaluation": {"local": protected.predict(cut(test, 48)), "persistence": reference.predict(test)},
    }
    spec = EvaluationSpec(
        "APA Copper", "baskoylu-flavell-2026", "per-split", "recording", "conditional",
        "prefix normalization and causal context, fixed training/validation allocations", 192, 192, 16,
        "23 neuron-class means", "deterministic", "prefix-z-scored fluorescence", "time-major",
        "none", "fair", "equal-recording summaries and pooled targets", 2027,
    )
    saved = {}
    contexts = [(c, "raw", 1.0) for c in (12, 24, 48, 96, 192)] + [(192, "multiscale", 10.0)]
    for context, feature, alpha in contexts:
        model = DirectRidge(feature=feature, alpha=alpha).fit(cut(train, context))
        name = f"{feature}_C{context}"
        for key in ("W", "xm", "xs", "ym"):
            saved[f"coef_{name}_{key}"] = getattr(model, key)
        for key, partition in (("validation", val), ("evaluation", test)):
            predictions[key][name] = model.predict(cut(partition, context))
    cross = np.empty_like(train.y)
    for recording in split.train:
        model = RidgeNLinear(alpha=1.0).fit(subset(full_train, full_train.recordings != recording))
        held = train.recordings == recording
        cross[held] = model.predict(subset(cut(train, 48), held))
    residual = train.y - cross
    saved["train_crossfit_local"] = cross
    saved["train_origin"] = train.origins
    saved["train_recording"] = train.recordings
    selected = groups(train, np.random.default_rng(4567))
    selected["delayed_global"] = selected["global"]
    for name, channels in selected.items():
        delay = 12 if name == "delayed_global" else 0
        coefficient, scale = fit_residual(features(train, channels, delay), residual)
        saved[f"group_{name}"] = channels
        saved[f"coef_{name}"] = coefficient
        saved[f"scale_{name}"] = scale
        for key, partition in (("validation", val), ("evaluation", test)):
            preds = predictions[key]
            preds[name] = add_residual(preds["local"], features(partition, channels, delay), coefficient, scale)
    val_preds = predictions["validation"]
    experts = ("local", "neighbor", "global")
    val_risk = {name: float(np.mean((val_preds[name] - val.y)**2)) for name in experts}
    static = min(experts, key=val_risk.__getitem__)
    augmented = min(experts[1:], key=val_risk.__getitem__)
    cutoff = np.median(regime(train), axis=0)
    val_state, test_state = [regime(partition) > cutoff for partition in (val, test)]
    val_local_loss = np.mean((val_preds["local"] - val.y)**2, axis=1)
    val_aug_loss = np.mean((val_preds[augmented] - val.y)**2, axis=1)
    val_state_gains = np.stack([
        (np.sum(np.where(val_state == state, val_local_loss - val_aug_loss, 0.0), axis=0)
         / np.maximum(np.sum(np.where(val_state == state, val_local_loss, 0.0), axis=0), 1e-15))
        for state in (False, True)
    ])
    gate = val_state_gains[test_state.astype(int), np.arange(val_state.shape[1])] >= .02
    random_gate = np.random.default_rng(4567).random(test_state.shape) < .5
    test_preds = predictions["evaluation"]
    test_preds["validation_best_static"] = test_preds[static]
    test_preds["fixed_mixture"] = .5 * (test_preds["local"] + test_preds[augmented])
    test_preds["random_gate"] = np.where(random_gate[:, None, :], test_preds[augmented], test_preds["local"])
    test_preds["learned_gate"] = np.where(gate[:, None, :], test_preds[augmented], test_preds["local"])
    expert_predictions = np.stack([test_preds[name] for name in experts])
    oracle = np.argmin(np.mean((expert_predictions - test.y)**2, axis=2), axis=0)
    test_preds["hindsight_oracle"] = np.take_along_axis(expert_predictions, oracle[None, :, None, :], axis=0)[0]
    saved.update(gate_learned=gate, gate_random=random_gate, state_cutoff=cutoff, oracle_choice=oracle)

    atlas = {"class_labels": split.audit["panel"], "recording_order": split.test,
             "regime_order": ["low recent increments", "high recent increments"], "gain": {}}
    result = {"dataset": split.audit, "split": {"train": split.train, "val": split.val, "evaluation": split.test},
              "origin_contract": "segment_start=320; origins 192:16:1264; absolute targets=320+origin+arange(16)",
              "scoring_contract": spec.to_dict(), "validation_best_static": static, "validated_augmented": augmented,
              "val_state_gains_by_class": val_state_gains.tolist(), "scores": {},
              "routing": {"random_gate_fraction": float(random_gate.mean()), "learned_gate_fraction": float(gate.mean()),
                          "hindsight_frequencies": [float((oracle == i).mean()) for i in range(len(experts))]}}
    for key, partition in (("validation", val), ("evaluation", test)):
        saved[f"{key}_target"] = partition.y
        saved[f"{key}_recording"] = partition.recordings
        saved[f"{key}_origin"] = partition.origins
        saved[f"{key}_absolute_target"] = 320 + partition.origins[:, None] + np.arange(16)
        saved[f"{key}_mask"] = np.ones(partition.y.shape, dtype=bool)
        saved[f"{key}_regime"] = val_state if key == "validation" else test_state
        scores = {}
        preds = predictions[key]
        for name, prediction in preds.items():
            saved[f"{key}_pred_{name}"] = prediction
            panel = final_deterministic(replace(spec, model_id=name), prediction, partition.y, preds["persistence"])
            by_rec = {str(rec): float(((prediction - partition.y)**2)[partition.recordings == rec].mean())
                      for rec in np.unique(partition.recordings)}
            scores[name] = {"pooled": panel, "per_recording_mse": by_rec, "equal_recording_mse": np.mean(list(by_rec.values()))}
        result["scores"][key] = scores
    local_error = (test_preds["local"] - test.y)**2
    base = np.asarray(list(result["scores"]["evaluation"]["local"]["per_recording_mse"].values()))
    for name in (*selected, "fixed_mixture", "random_gate", "learned_gate", "hindsight_oracle"):
        error = (test_preds[name] - test.y)**2
        gain = local_error - error
        by_rec = np.asarray(list(result["scores"]["evaluation"][name]["per_recording_mse"].values()))
        atlas["gain"][name] = {
            "class_by_horizon": gain.mean(axis=0).T.tolist(),
            "regime_by_horizon": [gain.transpose(0, 2, 1)[test_state == s].mean(axis=0).tolist() for s in (False, True)],
            "regime_origin_class_counts": [int((test_state == s).sum()) for s in (False, True)],
            "per_recording_class_by_horizon": [gain[test.recordings == r].mean(axis=0).T.tolist() for r in split.test],
            **paired_relative(base, by_rec, np.random.default_rng(8721)),
        }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "copper_predictions.npz", **saved)
    result["runtime"] = {"wall_seconds": time.monotonic() - started, "process_cpu_seconds": time.process_time() - cpu_started}
    (out / "copper_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "ATLAS_RAW_RESULTS.json").write_text(json.dumps(atlas, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({name: round(data["relative_improvement"] * 100, 3) for name, data in atlas["gain"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    execute(args.parameters, args.out)


if __name__ == "__main__":
    main()

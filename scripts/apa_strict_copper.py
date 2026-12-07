"""Exploratory recording-disjoint forecasting with training-only normalization."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.v10.biology import load_baskoylu
from neurobranch.v14.evaluate import final_deterministic
from neurobranch.v15 import DirectRidge, Persistence, Split, common_windows


def run(registry, out):
    wall, cpu = time.monotonic(), time.process_time()
    baseline = json.loads(registry.read_text(encoding="utf-8"))
    groups = baseline["split"]
    training_ids, validation_ids, evaluation_ids = [groups[k] for k in ("train", "val", "evaluation")]
    if len(set(training_ids + validation_ids + evaluation_ids)) != 27:
        raise ValueError("expected 27 unique recording IDs")
    raw, _, labels = load_baskoylu(scale="none", ids=training_ids + validation_ids + evaluation_ids)
    if labels != baseline["dataset"]["panel"]:
        raise ValueError("recording panel differs from the frozen assay")
    training = np.concatenate([raw[rec] for rec in training_ids])
    center, sd = training.mean(axis=0), training.std(axis=0) + 1e-8
    traces = {rec: SimpleNamespace(Y=(data - center) / sd) for rec, data in raw.items()}
    split = Split(traces, training_ids, validation_ids, evaluation_ids, baseline["dataset"])
    train = common_windows(split, training_ids, 192, 16)
    val, test = [common_windows(split, ids, 192, 16) for ids in (validation_ids, evaluation_ids)]
    saved = {"normalization_center": center, "normalization_sd": sd}
    scores = {}
    models = {
        "persistence": (1, Persistence()),
        "raw_C48": (48, DirectRidge(alpha=1)),
        "raw_C96": (96, DirectRidge(alpha=1)),
        "multiscale_C192": (192, DirectRidge(alpha=10, feature="multiscale")),
    }
    spec = EvaluationSpec(
        "strict Copper transfer", "baskoylu-flavell-2026", "per-split", "animal", "conditional",
        "training-only normalization and weights, fixed class identity assay, no target-session fitting",
        192, 192, 16, "23 neuron-class means", "deterministic", "training-z-scored raw fluorescence",
        "time-major", "none", "fair", "equal animals", 2027,
    )
    for model_name, (context, model) in models.items():
        model.fit(replace(train, x=train.x[:, -context:]))
        if isinstance(model, DirectRidge):
            saved.update({f"{model_name}_{field}": getattr(model, field) for field in ("W", "xm", "xs", "ym")})
    for name, part in (("validation", val), ("evaluation", test)):
        saved[f"{name}_target"] = part.y
        saved[f"{name}_mask"] = np.ones_like(part.y, dtype=bool)
        saved[f"{name}_animal"] = part.recordings
        saved[f"{name}_origin"] = part.origins
        saved[f"{name}_absolute_target"] = 320 + part.origins[:, None] + np.arange(16)
        scores[name] = {}
        persistence = models["persistence"][1].predict(part)
        for model_name, (context, model) in models.items():
            prediction = model.predict(replace(part, x=part.x[:, -context:]))
            saved[f"{name}_{model_name}"] = prediction
            contract = replace(spec, context_length=context, model_id=model_name)
            pooled = final_deterministic(contract, prediction, part.y, persistence)
            by_rec = {rec: final_deterministic(replace(contract, recording_id=rec), prediction[take],
                                               part.y[take], persistence[take])
                      for rec in np.unique(part.recordings) for take in [part.recordings == rec]}
            scores[name][model_name] = {"pooled": pooled, "equal_animal_mse": float(np.mean(
                [record["mse"] for record in by_rec.values()])), "per_animal": by_rec}
    winner = min(models, key=lambda model: scores["validation"][model]["equal_animal_mse"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "strict_predictions.npz", **saved)
    record = {"schema": "apa-copper-strict-01", "split": groups, "evaluation_spec": spec.to_dict(),
              "panel": labels, "validation_winner": winner, "scores": scores,
              "runtime": {"wall_seconds": time.monotonic() - wall, "process_cpu_seconds": time.process_time() - cpu}}
    (out / "strict_results.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(winner, {k: v["equal_animal_mse"] for k, v in scores["evaluation"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.registry, args.out)


if __name__ == "__main__":
    main()

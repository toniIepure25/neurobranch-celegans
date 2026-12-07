"""Independent CAPT-shaped reader and bounded local Track C sensitivity experiment."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from apa_capt_metric_check import pearson_by_trial
from neurobranch.evaluation_final import deterministic_panel
from neurobranch.v10.biology import load_baskoylu
from neurobranch.v15.models import _ridge


def align_trial(length, context, patch):
    if context < 1 or patch < 1:
        raise ValueError("context and patch must be positive")
    stop = (length // patch) * patch
    if stop < 2 * patch:
        return None
    start = min(max(patch, (context // patch) * patch), stop - patch)
    return slice(0, start), slice(start, stop)


def read_session_trials(path, split):
    if split not in {"train", "val", "test"}:
        raise ValueError("invalid trial split")
    with np.load(path, allow_pickle=False) as data:
        padded = data[f"{split}_padded_X"]
        lengths = data[f"{split}_lengths"]
        key = f"{split}_trial_ids"
        ids = data[key].astype(str) if key in data.files else np.arange(len(lengths)).astype(str)
        if padded.ndim != 3 or lengths.shape != (len(padded),) or ids.shape != lengths.shape:
            raise ValueError("expected [trials, neurons, padded_time] with aligned lengths and IDs")
        if (not np.issubdtype(lengths.dtype, np.integer) or (lengths < 0).any()
                or (lengths > padded.shape[2]).any() or len(set(ids)) != len(ids)):
            raise ValueError("invalid or duplicate trial metadata")
        return [(trial_id, row[:, :length].T) for trial_id, row, length in zip(ids, padded, lengths)]


def registry_summary(path, split, context, patch):
    source = json.loads(path.read_text(encoding="utf-8"))
    paths = [(path.parent / x).resolve() for x in source["paths"]]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("expected a nonempty ordered registry with unique session paths")
    rows = []
    for session, session_path in enumerate(paths):
        for trial, values in read_session_trials(session_path, split):
            spans = align_trial(len(values), context, patch)
            if spans is not None:
                context_slice, target_slice = spans
                rows.append({"session_index": session, "path": str(session_path), "trial_id": trial,
                             "true_length": len(values), "context": context_slice.stop,
                             "first_target": target_slice.start, "last_target_exclusive": target_slice.stop,
                             "n_units": values.shape[1], "tail_dropped": len(values) - target_slice.stop})
    return {"state": "processed registry inspection only", "split": split, "rows": rows}


def trialize(trace):
    if not np.isfinite(trace).all():
        raise ValueError("Track C exploratory assay requires a complete 23-class trace")
    n = len(trace) // 80
    trials = trace[:80*n].reshape(n, 80, trace.shape[1]).copy()
    for t in range(1, 80):
        trials[:, t] = .15 * trials[:, t] + .85 * trials[:, t-1]
    return trials


def fit_predictor(x, y, alpha):
    last = x[:, -1:]
    features = (x - last).transpose(0, 2, 1).reshape(-1, x.shape[1])
    residual = (y - last).transpose(0, 2, 1).reshape(-1, y.shape[1])
    return _ridge(features, residual, alpha)


def predict(x, fit):
    w, center, scale, drift = fit
    last = x[:, -1:]
    features = (x-last).transpose(0, 2, 1).reshape(-1, x.shape[1])
    return (((features-center)/scale) @ w + drift).reshape(len(x), x.shape[2], -1).transpose(0, 2, 1) + last


def metrics(pred, y, baseline, ids):
    corr = pearson_by_trial(pred, y)
    animal_scores = {}
    for rec in np.unique(ids):
        mask = ids == rec
        values = [c for c, keep in zip(corr, mask) if keep and c is not None]
        animal_scores[rec] = {**deterministic_panel(pred[mask], y[mask], baseline[mask]),
                              "pearson": float(np.mean(values)) if values else None}
    out = {}
    for key in animal_scores[next(iter(animal_scores))]:
        values = [x[key] for x in animal_scores.values() if x[key] is not None]
        out[key] = float(np.mean(values)) if values else None
    return {"equal_session": out, "sessions": animal_scores,
            "trial_pooled_pearson": float(np.mean([v for v in corr if v is not None]))
            if any(v is not None for v in corr) else None}


def run(archive, out):
    wall, cpu = time.monotonic(), time.process_time()
    prior = json.loads((archive / "CURRENT_PERFORMANCE_MATRIX.json").read_text(encoding="utf-8"))
    split = prior["split"]
    groups = {name: split[name] for name in ("train", "val", "evaluation")}
    raw, _, labels = load_baskoylu(scale="none", ids=sum(groups.values(), []))
    if labels != prior["dataset"]["panel"]:
        raise ValueError("unexpected Copper panel")
    by_id = {key: trialize(value) for key, value in raw.items()}
    training = np.concatenate([by_id[k] for k in groups["train"]])
    center, sd = training.mean(axis=(0, 1)), training.std(axis=(0, 1)) + 1e-8
    cohorts = {}
    for name, sessions in groups.items():
        data = (np.concatenate([by_id[k] for k in sessions])-center)/sd
        recs = np.concatenate([np.repeat(k, len(by_id[k])) for k in sessions])
        starts = np.concatenate([80*np.arange(len(by_id[k])) for k in sessions])
        cohorts[name] = data[:, :40], data[:, 40:], recs, starts
    x_train, y_train, _, _ = cohorts["train"]
    x_val, y_val, val_ids, _ = cohorts["val"]
    val_persistence = np.broadcast_to(x_val[:, -1:], y_val.shape)
    candidates = {}
    for penalty in (1, 10, 100):
        params = fit_predictor(x_train, y_train, penalty)
        panel = metrics(predict(x_val, params), y_val, val_persistence, val_ids)
        candidates[penalty] = (panel["equal_session"]["mse"], params)
    chosen = min(candidates, key=lambda a: candidates[a][0])
    raw_out = {"normalization_center": center, "normalization_sd": sd, "labels": np.asarray(labels)}
    for key, param in zip(("weights", "center", "scale", "bias"), candidates[chosen][1]):
        raw_out[f"fitted_{key}"] = param
    scores = {}
    for name in ("val", "evaluation"):
        x, y, ids, starts = cohorts[name]
        prediction = predict(x, candidates[chosen][1])
        baseline = np.broadcast_to(x[:, -1:], y.shape)
        scores[name] = {}
        for h in (24, 40):
            scores[name][f"first_{h}"] = {k: metrics(p[:, :h], y[:, :h], baseline[:, :h], ids)
                                        for k,p in (("local", prediction), ("persistence", baseline))}
        raw_out.update({f"{name}_{key}": val for key,val in {
            "input": x, "target": y, "prediction": prediction, "persistence": baseline,
            "mask": np.ones_like(y, bool), "session_id": ids, "trial_start": starts,
        }.items()})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "track_c_arrays.npz", **raw_out)
    report = {"schema": "apa-track-c80-1", "classification": "same deposit, researcher-defined trial grid and protocol",
              "preprocessing": "EMA alpha .15 reset per 80-frame trial, pooled train-only z-score",
              "context": 40, "horizon": 40, "source_pearson": "CAPT numerical trial reduction, equal session macro",
              "trial_grid": "nonoverlapping zero-anchored 80-frame blocks; no author registry",
              "theta": {"alpha": chosen, "selection_validation_mse": {k:v[0] for k,v in candidates.items()}},
              "group_trial_counts": {name: len(row[0]) for name,row in cohorts.items()},
              "score": scores, "runtime": {"wall_seconds": time.monotonic()-wall, "process_cpu_seconds": time.process_time()-cpu}}
    (out / "track_c.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k:v["local"]["equal_session"] for k,v in scores["evaluation"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path)
    group.add_argument("--registry", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--context", type=int, default=40)
    parser.add_argument("--patch", type=int, default=8)
    args = parser.parse_args()
    if args.registry:
        row = registry_summary(args.registry, args.split, args.context, args.patch)
        args.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        run(args.archive, args.out)


if __name__ == "__main__":
    main()

"""Benchmark runner for NeuroBranch V2 (Gate 0 protocol).

Protocol (frozen in ``.research/neurobranch-v2/EXPERIMENT_PROTOCOL.md`` before the run):

* outer split: leave-one-animal-out over the 27 recordings (development evidence);
* panel: ``strict`` — neuron labels present in the held-out animal *and in every*
  training animal, so no imputation is used in the primary arm; ``filled`` is a
  sensitivity arm;
* evaluation windows are **non-overlapping** (stride = lookback + max horizon);
* z-scoring statistics are fitted on the training animals only;
* hyperparameters: fixed a priori except the PCA rank of M04/M04r, which is chosen by
  an inner 3-fold day-grouped CV on the training animals only;
* two seeds for stochastic models, one deterministic fit for convex models;
* tasks reported separately: ``direct`` (window -> horizon) and ``recursive``
  (dynamics rolled forward).

Run one fold per process on the pod::

    python -m neurobranch.v2.bench --data-dir data --out folds/<animal>.json --folds <animal>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import (
    apply_stats,
    build_arrays,
    day_groups,
    load_recordings,
    make_windows,
    panel,
    train_stats,
)
from .metrics import (
    acf_error,
    coverage,
    crps_gaussian,
    covariance_error,
    energy_score_gaussian,
    nll_gaussian,
    pit_histogram,
    pit_values,
    r2,
    rmse,
)
from .models import MODEL_NOTES, build

DEFAULT_MODELS = (
    "M00", "M01", "M01r", "M02", "M03", "M04", "M04r", "M05", "M06",
    "M07", "M08", "M09", "M10", "M11", "M12", "M13", "M14", "M15",
    "M16",
    "M17",
    "M18",
)
STOCHASTIC = {"M07", "M08", "M09", "M10", "M11", "M13", "M14", "M15"}


def _score(mean: np.ndarray, std: np.ndarray, target: np.ndarray) -> dict:
    pits = pit_values(target, mean, std)
    return {
        "crps": crps_gaussian(target, mean, std),
        "nll": nll_gaussian(target, mean, std),
        "energy": energy_score_gaussian(target, mean, std, seed=0),
        "coverage_50": coverage(target, mean, std, 0.50),
        "coverage_90": coverage(target, mean, std, 0.90),
        "pit_chi2": pit_histogram(pits)["chi2"],
        "r2": r2(target, mean),
        "rmse": rmse(target, mean),
        "acf_error": acf_error(target, mean, max_lag=5),
        "cov_error": covariance_error(target, mean),
    }


def _inner_pca_dim(train_seqs: list[np.ndarray], groups: list[str], horizons: tuple[int, ...], candidates=(8, 16, 32)) -> int:
    """Day-grouped 3-fold inner selection of the PCA rank, scored by CRPS at h = max/2."""

    h_eval = max(1, min(horizons, key=lambda h: abs(h - 5)))
    best, best_score = candidates[0], np.inf
    uniq = sorted(set(groups))
    folds = [set(uniq[i::3]) for i in range(3)]
    for dim in candidates:
        scores = []
        for held in folds:
            tr = [s for s, g in zip(train_seqs, groups) if g not in held]
            te = [s for s, g in zip(train_seqs, groups) if g in held]
            if not tr or not te:
                continue
            model = build("M04", n_neurons=train_seqs[0].shape[1], config={"n_components": dim})
            model.fit(tr, horizons, seed=0)
            windows = make_windows({str(i): s for i, s in enumerate(te)}, lookback=16, horizons=horizons)
            mean, std = model.predict(windows.past, h_eval)
            scores.append(crps_gaussian(windows.future[h_eval], mean, std))
        score = float(np.mean(scores)) if scores else np.inf
        if score < best_score:
            best, best_score = dim, score
    return best


def run_fold(
    data_dir: str | Path,
    held_out: str,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seeds: tuple[int, ...] = (0, 1),
    panel_mode: str = "filled",
    min_frac: float = 0.8,
    lookback: int = 16,
    horizons: tuple[int, ...] = (1, 5, 10),
    epochs: int = 40,
    tune_pca: bool = True,
    model_config: dict | None = None,
) -> dict:
    started = time.time()
    recordings = load_recordings(data_dir)
    by_id = {r.animal_id: r for r in recordings}
    train_ids = [a for a in sorted(by_id) if a != held_out]
    labels = panel(recordings, held_out, train_ids, mode=panel_mode, min_frac=min_frac)
    arrays, filled = build_arrays(recordings, train_ids + [held_out], labels, fill=panel_mode == "filled")
    stats = train_stats(arrays, train_ids)
    scaled = apply_stats(arrays, stats)
    train_seqs = [scaled[a] for a in train_ids]
    test_windows = make_windows({held_out: scaled[held_out]}, lookback=lookback, horizons=horizons)
    groups = [by_id[a].day for a in train_ids]

    pca_config: dict = {}
    if tune_pca and any(m in {"M04", "M04r"} for m in models):
        dim = _inner_pca_dim(train_seqs, groups, horizons)
        pca_config = {"n_components": dim, "n_factors": max(4, dim // 2)}

    rows = []
    for model_id in models:
        config = dict(pca_config)
        config.update(model_config or {})
        config.update({"epochs": epochs})
        model_seeds = seeds if model_id in STOCHASTIC else (0,)
        for seed in model_seeds:
            t0 = time.time()
            model = build(model_id, n_neurons=len(labels), config=config)
            model.fit(train_seqs, horizons, seed=seed)
            scores = {}
            for h in horizons:
                mean, std = model.predict(test_windows.past, h)
                scores[str(h)] = _score(mean, std, test_windows.future[h])
            rows.append(
                {
                    "fold": held_out,
                    "model": model_id,
                    "task": getattr(model, "task", "recursive"),
                    "seed": seed,
                    "n_parameters": int(model.n_parameters()),
                    "panel_size": len(labels),
                    "filled_cells": int(filled),
                    "n_eval_windows": int(test_windows.past.shape[0]),
                    "n_train_animals": len(train_ids),
                    "fit_seconds": round(time.time() - t0, 2),
                    "scores": scores,
                    "loss_trace_tail": getattr(model, "loss_trace_", [])[-3:],
                    "pca_config": pca_config,
                }
            )
            print(
                f"[{held_out}] {model_id:5s} seed={seed} n={len(labels)} params={model.n_parameters():6d} "
                f"crps@1/5/10={scores[str(horizons[0])]['crps']:.3f}/{scores.get('5', scores[str(horizons[-1])])['crps']:.3f}/"
                f"{scores[str(horizons[-1])]['crps']:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return {
        "protocol": "v2-gate0",
        "fold": held_out,
        "panel_mode": panel_mode,
        "min_frac": min_frac,
        "lookback": lookback,
        "horizons": list(horizons),
        "epochs": epochs,
        "seeds": list(seeds),
        "models": list(models),
        "panel_labels": labels,
        "pca_config": pca_config,
        "rows": rows,
        "elapsed_seconds": round(time.time() - started, 1),
    }


def summarize(folds: list[dict]) -> dict:
    rows = [r for f in folds for r in f["rows"]]
    models = sorted({r["model"] for r in rows})
    horizons = [str(h) for h in folds[0]["horizons"]]
    animals = sorted({r["fold"] for r in rows})
    out: dict = {"by_model": {}, "deltas": {}, "n_folds": len(animals), "n_rows": len(rows)}
    for model in models:
        per_h = {}
        for h in horizons:
            vals = [r["scores"][h] for r in rows if r["model"] == model]
            per_h[h] = {
                key: float(np.mean([v[key] for v in vals]))
                for key in ("crps", "nll", "energy", "coverage_50", "coverage_90", "pit_chi2", "r2", "rmse", "acf_error", "cov_error")
            }
        out["by_model"][model] = {
            "task": next(r["task"] for r in rows if r["model"] == model),
            "n_parameters_median": int(np.median([r["n_parameters"] for r in rows if r["model"] == model])),
            "horizons": per_h,
        }

    def per_animal(model: str, h: str) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for r in rows:
            if r["model"] == model:
                acc.setdefault(r["fold"], []).append(r["scores"][h]["crps"])
        return {a: float(np.mean(v)) for a, v in acc.items()}

    # paired bootstrap over animals against the direct linear ceiling (M01)
    rng = np.random.default_rng(11)
    for model in models:
        if model == "M01":
            continue
        for h in horizons:
            a, b = per_animal(model, h), per_animal("M01", h)
            keys = sorted(set(a) & set(b))
            if len(keys) < 5:
                continue
            diff = np.array([a[k] - b[k] for k in keys])
            boot = np.array([np.mean(rng.choice(diff, diff.size, replace=True)) for _ in range(2000)])
            out["deltas"][f"{model}@{h}"] = {
                "vs": "M01",
                "delta": float(diff.mean()),
                "ci_low": float(np.percentile(boot, 2.5)),
                "ci_high": float(np.percentile(boot, 97.5)),
                "wins": int((diff < 0).sum()),
                "n": len(keys),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NeuroBranch V2 benchmark")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--folds", default="")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--panel-mode", default="filled", choices=["strict", "filled"])
    parser.add_argument("--min-frac", type=float, default=0.8)
    parser.add_argument("--lookback", type=int, default=16)
    parser.add_argument("--horizons", default="1,5,10")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--no-tune-pca", action="store_true")
    args = parser.parse_args(argv)

    recordings = load_recordings(args.data_dir)
    all_ids = [r.animal_id for r in recordings]
    folds = [f for f in (args.folds.split(",") if args.folds else all_ids) if f]
    horizons = tuple(int(h) for h in args.horizons.split(","))
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    seeds = tuple(int(s) for s in args.seeds.split(","))

    if len(folds) == 1:
        payload = run_fold(
            args.data_dir,
            folds[0],
            models=models,
            seeds=seeds,
            panel_mode=args.panel_mode,
            min_frac=args.min_frac,
            lookback=args.lookback,
            horizons=horizons,
            epochs=args.epochs,
            tune_pca=not args.no_tune_pca,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"wrote {out}")
        return 0

    payloads = [
        run_fold(
            args.data_dir,
            f,
            models=models,
            seeds=seeds,
            panel_mode=args.panel_mode,
            min_frac=args.min_frac,
            lookback=args.lookback,
            horizons=horizons,
            epochs=args.epochs,
            tune_pca=not args.no_tune_pca,
        )
        for f in folds
    ]
    merged = {
        "protocol": "v2-gate0",
        "panel_mode": args.panel_mode,
        "min_frac": args.min_frac,
        "lookback": args.lookback,
        "horizons": list(horizons),
        "epochs": args.epochs,
        "seeds": list(seeds),
        "model_notes": {m: MODEL_NOTES.get(m, "") for m in models},
        "folds": payloads,
        "summary": summarize(payloads),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(json.dumps(merged["summary"]["by_model"], indent=1)[:1500])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Leave-one-animal-out forecasting experiment (the pre-registered minimum test).

Protocol (frozen in ``.research/neurobranch-hsd-v1/report/06-implications-and-next-steps.md``):

* data: whole-brain calcium recordings, one animal per fold, shared identified-neuron space;
* inputs: a causal window of ``L`` frames ending at the forecast origin;
* horizons 1, 5 and 10 frames ahead;
* metrics: CRPS (primary), 50 %/90 % interval coverage, energy score, R^2 (descriptive);
* baselines: persistence, full VAR(1), PCA(10)+VAR;
* HSD variants: ``hsd_noctx`` (no operator bank, no MLP), ``hsd_ctx`` (operator bank, no MLP),
  ``hsd_full`` (operator bank + MLP residual);
* decision statistic: paired bootstrap over animals of the per-animal CRPS difference
  between ``hsd_full`` and ``pca_var`` at horizon 5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .data_real import fold_panel, load_recordings, stack_animals, zscore_by_train
from .forecast import (
    HORIZONS,
    HSDForecaster,
    PCAVARForecaster,
    PersistenceForecaster,
    RidgeVARForecaster,
    crps_gaussian,
    energy_score_gaussian,
    interval_coverage,
    make_windows,
    paired_bootstrap_delta,
    r2_score,
)

DEFAULT_MODELS = ("persistence", "full_var", "pca_var", "hsd_noctx", "hsd_ctx", "hsd_full")


def _build_models(names: tuple[str, ...], n_neurons: int, *, seed: int, epochs: int, length: int) -> dict:
    out: dict = {}
    for name in names:
        if name == "persistence":
            out[name] = PersistenceForecaster()
        elif name == "full_var":
            out[name] = RidgeVARForecaster()
        elif name == "pca_var":
            out[name] = PCAVARForecaster(n_components=10)
        elif name in {"hsd_noctx", "hsd_ctx", "hsd_full"}:
            out[name] = HSDForecaster(
                n_neurons,
                context_dependent=name != "hsd_noctx",
                nonlinear_residual=name == "hsd_full",
                epochs=epochs,
                seed=seed,
                length=length,
                label=name,
            )
        else:
            raise ValueError(f"unknown model {name}")
    return out


def _score(pred: dict[int, tuple[np.ndarray, np.ndarray]], windows, animal_index: int) -> dict:
    scores: dict[str, dict[str, float]] = {}
    y = {h: windows.future[h][windows.animal == animal_index] for h in pred}
    for h, (mean, std) in pred.items():
        scores[str(h)] = {
            "crps": crps_gaussian(y[h], mean, std),
            "energy": energy_score_gaussian(y[h], mean, std, seed=h),
            "coverage_50": interval_coverage(y[h], mean, std, 0.50),
            "coverage_90": interval_coverage(y[h], mean, std, 0.90),
            "r2": r2_score(y[h], mean),
            "mse": float(np.mean((y[h] - mean) ** 2)),
        }
    return scores


def run(
    data_dir: str | Path,
    *,
    out_path: str | Path,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seeds: tuple[int, ...] = (0, 1, 2),
    folds: list[str] | None = None,
    length: int = 16,
    stride: int = 8,
    epochs: int = 40,
    limit_recordings: int | None = None,
    panel_min_frac: float = 0.8,
    verbose: bool = True,
) -> dict:
    started = time.time()
    recordings = load_recordings(data_dir, limit=limit_recordings)
    recs_by_id = {rec.animal_id: rec for rec in recordings}
    animal_ids = sorted(recs_by_id)
    if folds:
        animal_ids = [a for a in animal_ids if a in set(folds)]

    results: list[dict] = []
    provenance = {
        "data_dir": str(data_dir),
        "n_recordings": len(recordings),
        "animal_ids": animal_ids,
        "alignment": "per-fold NeuroPAL label panel: labels carried by the held-out animal and by "
        f">= {panel_min_frac:.0%} of training animals; missing training columns are zero-filled (train mean)",
        "panel_min_frac": panel_min_frac,
        "horizons": list(HORIZONS),
        "length": length,
        "stride": stride,
        "seeds": list(seeds),
        "epochs": epochs,
        "models": list(models),
        "torch": _torch_version(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "file_hashes": _hash_files(sorted(Path(data_dir).glob("*cudata.h5"))[:64]),
    }
    fold_info: list[dict] = []

    for held_out in animal_ids:
        train_ids = [a for a in sorted(recs_by_id) if a != held_out]
        fold_labels, usable_train, frac = fold_panel(
            recordings, held_out, train_ids, min_frac=panel_min_frac
        )
        animals, filled = stack_animals(
            [recs_by_id[a] for a in usable_train + [held_out]], fold_labels, fill_missing=True
        )
        scaled, zmeta = zscore_by_train(animals, usable_train)
        train_arrays = [scaled[a] for a in usable_train]
        test_windows = make_windows([scaled[held_out]], length=length, stride=stride)
        fold_info.append(
            {
                "held_out": held_out,
                "n_neurons": len(fold_labels),
                "n_train_animals": len(usable_train),
                "train_frac_used": frac,
                "filled_columns": int(filled),
                "n_windows": int(test_windows.past.shape[0]),
            }
        )
        for seed in seeds:
            built = _build_models(models, len(fold_labels), seed=seed, epochs=epochs, length=length)
            for name, model in built.items():
                t0 = time.time()
                model.fit(train_arrays)  # persistence only estimates residual variance here
                pred = model.predict(test_windows.past)
                scores = _score(pred, test_windows, animal_index=0)
                results.append(
                    {
                        "held_out": held_out,
                        "seed": seed,
                        "model": name,
                        "n_neurons": len(fold_labels),
                        "n_train_animals": len(usable_train),
                        "filled_columns": int(filled),
                        "n_parameters": int(model.n_parameters()),
                        "fit_seconds": round(time.time() - t0, 2),
                        "n_windows": int(test_windows.past.shape[0]),
                        "scores": scores,
                        "zscore": zmeta,
                        "loss_trace": [round(v, 4) for v in getattr(model, "loss_trace", [])],
                    }
                )
                if verbose:
                    print(
                        f"[{held_out} seed={seed}] {name:12s} crps@5={scores['5']['crps']:.4f} "
                        f"r2@1={scores['1']['r2']:.3f} params={model.n_parameters()} n={len(fold_labels)} "
                        f"train={len(usable_train)} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
    provenance["folds"] = fold_info

    summary = _summarize(results, animal_ids)
    payload = {
        "experiment": "hsd_loocv_real",
        "note": "cross-animal forecasting on real whole-brain calcium recordings; not a causal claim",
        "provenance": provenance,
        "results": results,
        "summary": summary,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload


def _summarize(results: list[dict], animal_ids: list[str]) -> dict:
    models = sorted({r["model"] for r in results})
    seeds = sorted({r["seed"] for r in results})
    summary: dict = {"by_model": {}, "deltas_vs_pca_var": {}}
    for model in models:
        per_h: dict[str, dict[str, float]] = {}
        for h in (str(x) for x in HORIZONS):
            rows = [r["scores"][h] for r in results if r["model"] == model]
            per_h[h] = {
                key: float(np.mean([row[key] for row in rows]))
                for key in ("crps", "energy", "coverage_50", "coverage_90", "r2", "mse")
            }
            per_animal = [
                float(np.mean([r["scores"][h]["crps"] for r in results if r["model"] == model and r["held_out"] == a]))
                for a in animal_ids
            ]
            per_h[h]["crps_sd_across_folds"] = float(np.std(per_animal))
        summary["by_model"][model] = per_h

    def per_animal_crps(model: str, h: str) -> np.ndarray:
        vals = []
        for a in animal_ids:
            rows = [r["scores"][h]["crps"] for r in results if r["model"] == model and r["held_out"] == a]
            if rows:
                vals.append(float(np.mean(rows)))
        return np.asarray(vals, dtype=np.float64)

    for model in models:
        if model == "pca_var":
            continue
        for h in ("1", "5", "10"):
            a = per_animal_crps(model, h)
            b = per_animal_crps("pca_var", h)
            if a.size == b.size and a.size > 1:
                summary["deltas_vs_pca_var"][f"{model}@{h}"] = paired_bootstrap_delta(a, b, seed=7)
    summary["n_folds"] = len(animal_ids)
    summary["n_seeds"] = len(seeds)
    return summary


def _torch_version() -> str:
    try:
        import torch  # noqa: PLC0415

        return torch.__version__
    except Exception:  # noqa: BLE001
        return "unavailable"


def _hash_files(paths: list[Path]) -> dict[str, str]:
    out = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        out[path.name] = digest.hexdigest()[:16]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leave-one-animal-out forecasting experiment")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--folds", default="")
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--limit-recordings", type=int, default=0)
    parser.add_argument("--panel-min-frac", type=float, default=0.8)
    args = parser.parse_args(argv)
    payload = run(
        args.data_dir,
        out_path=args.out,
        models=tuple(m.strip() for m in args.models.split(",") if m.strip()),
        seeds=tuple(int(s) for s in args.seeds.split(",") if s.strip()),
        folds=[f.strip() for f in args.folds.split(",") if f.strip()] or None,
        length=args.length,
        stride=args.stride,
        epochs=args.epochs,
        limit_recordings=args.limit_recordings or None,
        panel_min_frac=args.panel_min_frac,
    )
    print(json.dumps(payload["summary"]["by_model"], indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Connectome-constrained held-out-animal benchmark on Baskoylu & Flavell (2026).

The test animals are never used to fit the scaler, select the ridge penalty, or
choose the connectome null.  The primary endpoint is H=20 free-running MSE skill
against persistence.  A positive result would be a predictive gain for a
structural constraint, not a causal or digital-twin claim.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neurobranch.mechanistic.data import (
    DEFAULT_CONNECTOME,
    build_dataset,
    fit_scaler,
    split_animals,
    stack_transitions,
)
from neurobranch.mechanistic.evaluate import (
    aggregate,
    bootstrap_mean,
    evaluate_model,
)
from neurobranch.mechanistic.model import DynamicsModel, fit_ridge, support_for

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "mechanistic_h100"
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)
HORIZONS = (1, 20, 50)
STRIDE = 10


def _fit_support(
    support: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    obs_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    obs_val: np.ndarray,
    dataset,
    val_ids: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    name: str,
) -> tuple[DynamicsModel, dict[str, float]]:
    best: tuple[float, float, DynamicsModel] | None = None
    table: dict[str, float] = {}
    for lam in LAMBDAS:
        model = fit_ridge(
            x_train, y_train, obs_train, support, ridge=lam, name=f"{name}:{lam}"
        )
        metrics = evaluate_model(
            model, dataset, val_ids, mean, std, horizons=(20,), stride=STRIDE
        )
        skill = float(
            np.nanmean([v["skill_h20"] for v in metrics.values() if np.isfinite(v["skill_h20"])])
        )
        table[str(lam)] = skill
        if best is None or (np.isfinite(skill) and skill > best[0]):
            best = (skill, lam, model)
    if best is None:
        raise RuntimeError(f"no ridge fit for {name}")
    # Refit the selected penalty on train+validation, still without test data.
    x_fit = np.concatenate([x_train, x_val])
    y_fit = np.concatenate([y_train, y_val])
    obs_fit = np.concatenate([obs_train, obs_val])
    model = fit_ridge(x_fit, y_fit, obs_fit, support, ridge=best[1], name=f"{name}:{best[1]}")
    return model, table


def _verdict(summary: dict[str, Any], deltas: dict[str, Any]) -> dict[str, Any]:
    primary = summary["connectome"]
    dense = summary["dense"]
    shuffled = summary["shuffled"]
    passes_positive = np.isfinite(primary["h20_mean"]) and primary["h20_mean"] > 0.05
    passes_ci = np.isfinite(primary["h20_ci_low"]) and primary["h20_ci_low"] > 0.0
    beats_dense = np.isfinite(deltas["connectome_minus_dense"]["mean"]) and (
        deltas["connectome_minus_dense"]["ci_low"] > 0.0
    )
    beats_shuffled = np.isfinite(deltas["connectome_minus_shuffled"]["mean"]) and (
        deltas["connectome_minus_shuffled"]["mean"] > 0.0
    )
    supported = bool(passes_positive and passes_ci and beats_dense and beats_shuffled)
    return {
        "supported": supported,
        "passes_positive_skill": bool(passes_positive),
        "passes_animal_ci": bool(passes_ci),
        "beats_dense": bool(beats_dense),
        "beats_shuffled_point": bool(beats_shuffled),
        "decision": "SUPPORTED_EXPLORATORY" if supported else "NOT_SUPPORTED",
        "note": (
            "Predictive structural-constraint result only. Not a causal effect, "
            "not a biophysical simulation, and not a validated digital twin."
        ),
        "dense_h20_mean": dense["h20_mean"],
        "shuffled_h20_mean": shuffled["h20_mean"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/baskoylu2026/files")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/raw/baskoylu2026/neuropal_labels.tsv")
    parser.add_argument("--connectome", type=Path, default=ROOT / DEFAULT_CONNECTOME)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--min-animals", type=int, default=22)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--source-head", default="")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)

    dataset = build_dataset(
        args.data_dir, args.labels, args.connectome, min_animals=args.min_animals
    )
    split = split_animals(dataset, seed=args.seed)
    mean, std = fit_scaler(dataset, split["train"])
    x_train, y_train, obs_train = stack_transitions(dataset, split["train"], mean, std)
    x_val, y_val, obs_val = stack_transitions(dataset, split["validation"], mean, std)
    x_test, y_test, obs_test = stack_transitions(dataset, split["test"], mean, std)

    rng = np.random.default_rng(args.seed + 1700)
    specs: list[tuple[str, np.ndarray]] = [
        ("dense", support_for("dense", dataset.mask, rng)),
        ("diagonal", support_for("diagonal", dataset.mask, rng)),
        ("connectome", support_for("connectome", dataset.mask, rng)),
        ("shuffled", support_for("shuffled", dataset.mask, rng)),
        ("two_hop", support_for("two_hop", dataset.mask, rng)),
    ]

    models: dict[str, DynamicsModel] = {
        "persistence": DynamicsModel(
            name="persistence",
            A=np.eye(dataset.n_cells),
            b=np.zeros(dataset.n_cells),
            support=np.eye(dataset.n_cells, dtype=bool),
            ridge=0.0,
        )
    }
    selection: dict[str, dict[str, float]] = {}
    supports: dict[str, np.ndarray] = {}
    for name, support in specs:
        model, table = _fit_support(
            support,
            x_train,
            y_train,
            obs_train,
            x_val,
            y_val,
            obs_val,
            dataset,
            split["validation"],
            mean,
            std,
            name,
        )
        models[name] = model
        supports[name] = support
        selection[name] = table

    test_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for name, model in models.items():
        test_metrics[name] = evaluate_model(
            model, dataset, split["test"], mean, std, horizons=HORIZONS, stride=STRIDE
        )

    summary: dict[str, Any] = {}
    for name, per_animal in test_metrics.items():
        h20 = np.array([v["skill_h20"] for v in per_animal.values()], dtype=float)
        mean_h20, low_h20, high_h20 = bootstrap_mean(h20, n_boot=args.n_boot, seed=args.seed)
        summary[name] = {
            "h20_mean": mean_h20,
            "h20_ci_low": low_h20,
            "h20_ci_high": high_h20,
            "h50_mean": aggregate(per_animal, "skill_h50")["mean"],
            "h50_median": aggregate(per_animal, "skill_h50")["median"],
            "one_step_r2_mean": aggregate(per_animal, "one_step_r2")["mean"],
            "h1_skill_mean": aggregate(per_animal, "skill_h1")["mean"],
            "n_test_animals": int(np.isfinite(h20).sum()),
            "ridge": models[name].ridge,
            "support_edges": int(supports.get(name, models[name].support).sum()),
            "negative_animals_h20": int(np.sum(h20 < 0)),
        }

    deltas: dict[str, Any] = {}
    for other in ("dense", "shuffled", "diagonal", "two_hop"):
        a = np.array([test_metrics["connectome"][k]["skill_h20"] for k in split["test"]])
        b = np.array([test_metrics[other][k]["skill_h20"] for k in split["test"]])
        diff = a - b
        m, lo, hi = bootstrap_mean(diff, n_boot=args.n_boot, seed=args.seed + 11)
        deltas[f"connectome_minus_{other}"] = {
            "mean": m,
            "ci_low": lo,
            "ci_high": hi,
            "wins": int(np.sum(diff > 0)),
            "n": int(np.isfinite(diff).sum()),
        }

    verdict = _verdict(summary, deltas)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_head": args.source_head,
        "protocol": {
            "question": (
                "Does a structural connectome support improve held-out-animal "
                "prediction of whole-brain calcium dynamics?"
            ),
            "unit": "animal",
            "split_seed": args.seed,
            "min_animals": args.min_animals,
            "ridge_grid": LAMBDAS,
            "horizons": HORIZONS,
            "stride": STRIDE,
            "primary_endpoint": "H20 free-running MSE skill versus persistence",
            "selection": "lambda selected on validation animals; refit on train+validation",
            "test_access": "held-out animals evaluated once",
        },
        "dataset": dataset.metadata,
        "split": split,
        "selection_validation_h20": selection,
        "summary": summary,
        "deltas": deltas,
        "verdict": verdict,
        "provenance": {
            "kernel": "H100 pod; Python/NumPy CPU closed-form ridge",
            "raw_data": "Baskoylu & Flavell (2026), CC0-1.0",
            "connectome": "Witvliet et al. (2020) edge export",
            "raw_data_hashes": dataset.metadata["source_sha256"],
            "git_commit": args.source_head,
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.out / "dataset_audit.json").write_text(
        json.dumps(
            {
                "dataset": dataset.metadata,
                "split": split,
                "cells": list(dataset.cells),
                "support": {
                    name: {
                        "edges": int(s.sum()),
                        "density": float(s.mean()),
                    }
                    for name, s in supports.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rows = []
    for name, per_animal in test_metrics.items():
        for animal_id, values in per_animal.items():
            rows.append({"model": name, "animal_id": animal_id, **values})
    pd.DataFrame(rows).to_csv(args.out / "metrics.csv", index=False)

    # One-step held-out predictions, for independent metric recomputation.
    np.savez_compressed(
        args.out / "test_predictions.npz",
        animal_ids=np.array(split["test"]),
        observed=obs_test,
        y_true=y_test,
        **{f"pred_{name}": models[name].predict(x_test) for name in models},
    )

    labels = list(summary)
    means = [summary[m]["h20_mean"] for m in labels]
    lows = [summary[m]["h20_ci_low"] for m in labels]
    highs = [summary[m]["h20_ci_high"] for m in labels]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=180)
    colors = ["#6b7280", "#9ca3af", "#2563eb", "#d97706", "#7c3aed"]
    ax.bar(labels, means, color=colors[: len(labels)], width=0.64)
    ax.errorbar(
        labels,
        means,
        yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
        fmt="none",
        ecolor="#111827",
        capsize=4,
        linewidth=1.1,
    )
    ax.axhline(0.0, color="#111827", linewidth=1.0)
    ax.set_ylabel("H20 MSE skill vs persistence")
    ax.set_title("Held-out-animal whole-brain prediction (Baskoylu 2026)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "figures" / "primary_h20.png")
    plt.close(fig)

    print(json.dumps({"summary": summary, "verdict": verdict}, indent=2))


if __name__ == "__main__":
    main()

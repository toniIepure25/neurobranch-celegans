"""Export fitted benchmark coefficients for independent inspection.

The primary benchmark result is in ``reports/mechanistic_h100/summary.json``.
This script refits the same supports and selected penalties and writes
``models.npz``.  It does not re-evaluate or alter the test result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neurobranch.mechanistic.data import (
    DEFAULT_CONNECTOME,
    build_dataset,
    fit_scaler,
    split_animals,
    stack_transitions,
)
from neurobranch.mechanistic.model import fit_ridge, support_for

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/baskoylu2026/files")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/raw/baskoylu2026/neuropal_labels.tsv")
    parser.add_argument("--connectome", type=Path, default=ROOT / DEFAULT_CONNECTOME)
    parser.add_argument("--summary", type=Path, default=ROOT / "reports/mechanistic_h100/summary.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/mechanistic_h100/models.npz")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    dataset = build_dataset(args.data_dir, args.labels, args.connectome, min_animals=22)
    split = split_animals(dataset, seed=17)
    mean, std = fit_scaler(dataset, split["train"])
    fit_ids = split["train"] + split["validation"]
    x_fit, y_fit, obs_fit = stack_transitions(dataset, fit_ids, mean, std)

    rng = np.random.default_rng(17 + 1700)
    specs = {
        "dense": support_for("dense", dataset.mask, rng),
        "diagonal": support_for("diagonal", dataset.mask, rng),
        "connectome": support_for("connectome", dataset.mask, rng),
        "shuffled": support_for("shuffled", dataset.mask, rng),
        "two_hop": support_for("two_hop", dataset.mask, rng),
    }
    payload: dict[str, np.ndarray] = {
        "cells": np.array(dataset.cells),
        "mean": mean,
        "std": std,
    }
    for name, support in specs.items():
        ridge = float(summary["summary"][name]["ridge"])
        model = fit_ridge(x_fit, y_fit, obs_fit, support, ridge=ridge, name=name)
        payload[f"A_{name}"] = model.A
        payload[f"b_{name}"] = model.b
        payload[f"support_{name}"] = model.support
        payload[f"ridge_{name}"] = np.array(ridge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(json.dumps({"out": str(args.out), "models": sorted(specs)}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"export failed: {exc}", file=sys.stderr)
        raise

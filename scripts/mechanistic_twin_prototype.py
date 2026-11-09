"""State-estimation prototype on held-out animals.

This is not a validated digital twin.  It asks whether online observation of a
subset of cells improves prediction of the unobserved remainder relative to an
open-loop rollout from the same initial state.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neurobranch.mechanistic.data import (
    DEFAULT_CONNECTOME,
    apply_scaler,
    build_dataset,
    fit_scaler,
    split_animals,
    stack_transitions,
)
from neurobranch.mechanistic.evaluate import bootstrap_mean
from neurobranch.mechanistic.model import fit_ridge, support_for

ROOT = Path(__file__).resolve().parents[1]


def _mse(pred: np.ndarray, true: np.ndarray, cols: np.ndarray) -> float:
    diff = pred[:, cols] - true[:, cols]
    return float(np.mean(np.square(diff)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/baskoylu2026/files")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/raw/baskoylu2026/neuropal_labels.tsv")
    parser.add_argument("--connectome", type=Path, default=ROOT / DEFAULT_CONNECTOME)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/mechanistic_h100")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--observe-fraction", type=float, default=0.5)
    args = parser.parse_args()

    dataset = build_dataset(args.data_dir, args.labels, args.connectome, min_animals=22)
    split = split_animals(dataset, seed=args.seed)
    mean, std = fit_scaler(dataset, split["train"])
    fit_ids = split["train"] + split["validation"]
    x_fit, y_fit, obs_fit = stack_transitions(dataset, fit_ids, mean, std)
    support = support_for("connectome", dataset.mask, np.random.default_rng(args.seed))
    model = fit_ridge(x_fit, y_fit, obs_fit, support, ridge=args.ridge, name="connectome")

    rng = np.random.default_rng(args.seed + 501)
    per_animal: dict[str, dict[str, float]] = {}
    for animal_id in split["test"]:
        a = dataset.animal(animal_id)
        z = apply_scaler(a, mean, std)
        observed = np.flatnonzero(a.observed)
        if observed.size < 4:
            continue
        n_observe = max(2, int(round(args.observe_fraction * observed.size)))
        observe = np.sort(rng.choice(observed, size=n_observe, replace=False))
        hidden = np.setdiff1d(observed, observe)
        if hidden.size == 0:
            continue
        open_loop = model.rollout(z[0], z.shape[0] - 1)
        state = z[0].copy()
        assimilated = np.empty((z.shape[0] - 1, z.shape[1]), dtype=np.float64)
        for t in range(z.shape[0] - 1):
            state[observe] = z[t, observe]
            state = model.predict(state)
            assimilated[t] = state
        mse_open = _mse(open_loop, z[1:], hidden)
        mse_assim = _mse(assimilated, z[1:], hidden)
        per_animal[animal_id] = {
            "mse_open_loop": mse_open,
            "mse_assimilated": mse_assim,
            "improvement": 1.0 - mse_assim / mse_open if mse_open > 0 else float("nan"),
            "n_observed": int(observe.size),
            "n_hidden": int(hidden.size),
        }

    improvements = np.array([v["improvement"] for v in per_animal.values()])
    mean_imp, low, high = bootstrap_mean(improvements, n_boot=2000, seed=args.seed)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PROTOTYPE_ONLY_NOT_A_VALIDATED_DIGITAL_TWIN",
        "protocol": {
            "question": (
                "Does online observation of a subset of cells improve prediction of "
                "the unobserved remainder relative to open-loop rollout?"
            ),
            "observe_fraction": args.observe_fraction,
            "ridge": args.ridge,
            "test_animals": split["test"],
            "seed": args.seed,
            "warning": "State estimation only; no perturbation, no causal claim.",
        },
        "per_animal": per_animal,
        "summary": {
            "mean_improvement": mean_imp,
            "ci_low": low,
            "ci_high": high,
            "n_animals": int(np.isfinite(improvements).sum()),
            "n_positive": int(np.sum(improvements > 0)),
        },
    }
    (args.out / "twin_prototype.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=180)
    ax.bar(list(per_animal), [v["improvement"] for v in per_animal.values()], color="#0f766e")
    ax.axhline(0.0, color="#111827", linewidth=1)
    ax.set_ylabel("MSE improvement on hidden cells")
    ax.set_title("Online state-estimation prototype (held-out animals)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(args.out / "figures" / "twin_prototype.png")
    plt.close(fig)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()

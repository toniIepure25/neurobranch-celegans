"""Runnable smoke experiment for NeuroBranch-HSD.

Generates a switching-VAR system with a known discrete context, trains the
model with and without context-dependent transitions, and writes held-out
forecast metrics to ``artifacts/hsd/smoke.json``.

This is a synthetic code check.  It is not evidence about C. elegans.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neurobranch.hsd import HSDModel, evaluate_model, generate_switching_var, train_model  # noqa: E402
from neurobranch.hsd.data import standardize_sequence  # noqa: E402


def _flatten_metrics(report: dict) -> dict:
    out = {
        "r2": report["r2"],
        "crps": report["crps"],
        "mse": report["mse"],
        "energy_score": report["energy_score"],
        "coverage_50": report["coverage"]["50"],
        "coverage_90": report["coverage"]["90"],
    }
    return out


def run(epochs: int = 200, seed: int = 11) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = generate_switching_var(
        n_steps=2000,
        n_neurons=16,
        n_states=2,
        noise=0.12,
        spectral_radius=0.9,
        mean_dwell=180,
        tau=3.0,
        kernel_length=12,
        obs_noise=0.03,
        seed=seed,
    )
    y = np.asarray(data["y"], dtype=np.float64)
    # Chronological split, with z-score statistics fitted on train only.
    train_raw = y[:1400]
    val_raw = y[1400:1600]
    test_raw = y[1600:]
    train, mean, std = standardize_sequence(train_raw)
    val = ((val_raw - mean) / std).astype(np.float32)
    test = ((test_raw - mean) / std).astype(np.float32)

    common = {
        "n_neurons": 16,
        "dz": 4,
        "n_bases": 2,
        "hidden": 32,
        "basis_rank": 4,
        "kernel_length": 12,
        "rollout_steps": 3,
        "kl_weight": 1e-3,
        "epochs": int(epochs),
        "seed": int(seed),
    }
    starts = np.linspace(20, len(test) - 12, 8, dtype=int).tolist()
    results: dict[str, dict] = {}
    histories: dict[str, dict] = {}

    for label, context_dependent in (("context_dependent", True), ("no_context", False)):
        torch.manual_seed(seed)
        model = HSDModel(
            n_neurons=common["n_neurons"],
            dz=common["dz"],
            n_bases=common["n_bases"],
            hidden=common["hidden"],
            basis_rank=common["basis_rank"],
            context_dependent=context_dependent,
            nonlinear_residual=True,
            kernel_length=common["kernel_length"],
        )
        begin = time.perf_counter()
        history = train_model(
            model,
            train,
            val_data=val,
            epochs=epochs,
            batch_size=16,
            window=64,
            lr=1e-3,
            seed=seed,
            rollout_steps=common["rollout_steps"],
            kl_weight=common["kl_weight"],
            verbose=False,
        )
        elapsed = time.perf_counter() - begin
        report = evaluate_model(model, test, starts, horizons=(1, 5, 10), n_samples=20, seed=seed)
        results[label] = {
            **_flatten_metrics(report),
            "n_parameters": int(sum(p.numel() for p in model.parameters())),
            "train_seconds": round(float(elapsed), 3),
            "best_epoch": history["best_epoch"],
            "best_val_loss": history["best_val_loss"],
        }
        histories[label] = {
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
        }

    delta = {
        "r2_h1": results["context_dependent"]["r2"]["1"] - results["no_context"]["r2"]["1"],
        "r2_h5": results["context_dependent"]["r2"]["5"] - results["no_context"]["r2"]["5"],
        "r2_h10": results["context_dependent"]["r2"]["10"] - results["no_context"]["r2"]["10"],
        "crps_h10": results["no_context"]["crps"]["10"] - results["context_dependent"]["crps"]["10"],
    }
    payload = {
        "experiment": "hsd_switching_var_smoke",
        "synthetic_only": True,
        "warning": "Synthetic code check; not biological evidence and not a causal intervention.",
        "config": common,
        "dataset": {
            "generator": "switching_var",
            "n_steps": 2000,
            "n_neurons": 16,
            "n_states": 2,
            "mean_dwell": 180,
            "split": {"train": 1400, "val": 200, "test": 400},
            "test_starts": starts,
            "standardized": True,
            "context_switch_count": int(np.sum(np.diff(data["context"]) != 0)),
        },
        "results": results,
        "delta_context_minus_no_context": delta,
        "histories_tail": histories,
    }
    out_path = ROOT / "artifacts" / "hsd" / "smoke.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    payload = run()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

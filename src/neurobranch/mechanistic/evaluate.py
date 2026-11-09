"""Evaluation utilities for the mechanistic benchmark."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from neurobranch.mechanistic.data import MechanisticDataset, apply_scaler
from neurobranch.mechanistic.model import DynamicsModel


def masked_mse(y_true: np.ndarray, y_pred: np.ndarray, observed: np.ndarray) -> float:
    mask = observed.astype(bool)
    if not mask.any():
        return float("nan")
    diff = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.mean(np.square(diff[mask])))


def one_step_r2(y_true: np.ndarray, y_pred: np.ndarray, observed: np.ndarray) -> float:
    mask = observed.astype(bool)
    if not mask.any():
        return float("nan")
    diff = np.asarray(y_pred) - np.asarray(y_true)
    sse = float(np.sum(np.square(diff[mask])))
    centered = np.asarray(y_true)[mask] - np.mean(np.asarray(y_true)[mask])
    sst = float(np.sum(np.square(centered)))
    if sst <= 1e-12:
        return float("nan")
    return 1.0 - sse / sst


def rollout_skill(
    model: DynamicsModel,
    x: np.ndarray,
    observed: np.ndarray,
    *,
    horizon: int,
    stride: int,
) -> float:
    """Pooled free-running skill against persistence for one animal."""
    n_frames = x.shape[0]
    starts = list(range(0, max(n_frames - horizon, 0), stride))
    if not starts:
        return float("nan")
    sse_model = 0.0
    sse_persist = 0.0
    count = 0
    for start in starts:
        true = x[start + 1 : start + 1 + horizon]
        if true.shape[0] != horizon:
            continue
        pred = model.rollout(x[start], horizon)
        persist = np.broadcast_to(x[start], true.shape)
        for pred_arr, base_arr in ((pred, persist),):
            diff_m = pred_arr - true
            diff_p = base_arr - true
            sse_model += float(np.sum(np.square(diff_m[:, observed])))
            sse_persist += float(np.sum(np.square(diff_p[:, observed])))
            count += int(observed.sum()) * horizon
    if count == 0 or sse_persist <= 1e-12:
        return float("nan")
    return 1.0 - sse_model / sse_persist


def evaluate_model(
    model: DynamicsModel,
    dataset: MechanisticDataset,
    ids: Iterable[str],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    horizons: tuple[int, ...] = (1, 20, 50),
    stride: int = 10,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for animal_id in ids:
        a = dataset.animal(animal_id)
        z = apply_scaler(a, mean, std)
        pred = model.predict(z[:-1])
        one_step = one_step_r2(z[1:], pred, np.broadcast_to(a.observed, pred.shape))
        row = {"one_step_r2": one_step}
        for horizon in horizons:
            row[f"skill_h{horizon}"] = rollout_skill(
                model, z, a.observed, horizon=horizon, stride=stride
            )
        out[animal_id] = row
    return out


def aggregate(values: dict[str, dict[str, float]], key: str) -> dict[str, float]:
    arr = np.array([v[key] for v in values.values() if np.isfinite(v[key])], dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "n": 0}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "n": int(arr.size),
    }


def bootstrap_mean(
    values: np.ndarray, *, n_boot: int = 2000, seed: int = 17
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )

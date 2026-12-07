"""Deterministic forecast metrics for the v14-eval-1 interface."""

from __future__ import annotations

import numpy as np


def _pair(pred, target):
    p = np.asarray(pred, float)
    y = np.asarray(target, float)
    if p.shape != y.shape:
        raise ValueError(f"prediction/target shape mismatch: {p.shape} vs {y.shape}")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("non-finite prediction or target")
    return p, y


def mse(pred, target) -> float:
    p, y = _pair(pred, target)
    return float(np.mean((p - y) ** 2))


def rmse(pred, target) -> float:
    return float(np.sqrt(mse(pred, target)))


def mae(pred, target) -> float:
    p, y = _pair(pred, target)
    return float(np.mean(np.abs(p - y)))


def relative_mse(pred, target, reference) -> float:
    """MSE(model) / MSE(reference); lower is better, 1 = reference."""
    den = mse(reference, target)
    num = mse(pred, target)
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def prediction_score(pred, target, reference) -> float:
    """1 - MSE(model)/MSE(reference); higher is better, 0 = reference."""
    return 1.0 - relative_mse(pred, target, reference)


def deterministic_panel(pred, target, reference) -> dict:
    return {
        "mse": mse(pred, target), "rmse": rmse(pred, target), "mae": mae(pred, target),
        "relative_mse": relative_mse(pred, target, reference),
        "prediction_score": prediction_score(pred, target, reference),
    }

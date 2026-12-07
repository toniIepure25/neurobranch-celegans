"""Metric helpers with subject-level aggregation and paired bootstrap."""

from __future__ import annotations

import numpy as np


def mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((y - yhat) ** 2))


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def pearson(y: np.ndarray, yhat: np.ndarray) -> float:
    a = y.ravel() - y.mean()
    b = yhat.ravel() - yhat.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 0 else 0.0


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def normalized_mse(y: np.ndarray, yhat: np.ndarray, reference_var: float) -> float:
    return mse(y, yhat) / reference_var


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    classes = np.unique(y)
    recalls = [np.mean(pred[y == c] == c) for c in classes]
    return float(np.mean(recalls))


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    classes = np.unique(y)
    scores = []
    for c in classes:
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores))


def bootstrap_ci(values: np.ndarray, n_draws: int = 10000, seed: int = 20261207) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_draws, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def paired_summary(a: np.ndarray, b: np.ndarray, seed: int = 20261207) -> dict:
    """Paired subject-level difference ``a - b`` with a percentile bootstrap CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = bootstrap_ci(d, seed=seed)
    return {
        "mean_difference": float(d.mean()),
        "ci95": [lo, hi],
        "n": int(len(d)),
        "n_positive": int(np.sum(d > 0)),
        "n_negative": int(np.sum(d < 0)),
    }

"""Small deterministic baselines with a common rollout interface.

Every baseline is fitted on a single observed sequence ``[T, N]`` and exposes

``predict(context, horizon=1) -> [horizon, N]``

where ``context`` is the observed history up to the desired forecast origin.
The baselines deliberately operate on the observed calcium traces, not on the
HSD latent states, so comparisons are not given a representation advantage.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["PersistenceBaseline", "VARBaseline", "PCAVARBaseline"]


def _validate_sequence(sequence: np.ndarray) -> np.ndarray:
    arr = np.asarray(sequence, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected [T, N], got {arr.shape}")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("sequence must have T >= 2 and N >= 1")
    if not np.isfinite(arr).all():
        raise ValueError("sequence contains non-finite values")
    return arr


def _lagged_design(y: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    if y.shape[0] <= lags:
        raise ValueError("sequence is too short for the requested number of lags")
    rows = y.shape[0] - lags
    design = np.ones((rows, 1 + lags * y.shape[1]), dtype=np.float64)
    for lag in range(1, lags + 1):
        start = lags - lag
        design[:, 1 + (lag - 1) * y.shape[1] : 1 + lag * y.shape[1]] = y[start : start + rows]
    target = y[lags:]
    return design, target


def _ridge_solve(design: np.ndarray, target: np.ndarray, ridge: float) -> np.ndarray:
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    gram = design.T @ design
    if ridge > 0:
        gram = gram + ridge * np.eye(gram.shape[0])
    return np.linalg.solve(gram, design.T @ target)


class _Baseline:
    def fit(self, sequence: np.ndarray) -> "_Baseline":  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class PersistenceBaseline(_Baseline):
    """Repeat the last observed value."""

    def fit(self, sequence: np.ndarray) -> "PersistenceBaseline":
        _validate_sequence(sequence)
        return self

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        arr = _validate_sequence(context)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        return np.repeat(arr[-1:].copy(), horizon, axis=0)


class VARBaseline(_Baseline):
    """Full least-squares or ridge VAR on observed traces."""

    def __init__(self, *, lags: int = 1, ridge: float = 1e-4) -> None:
        if lags < 1:
            raise ValueError("lags must be >= 1")
        self.lags = int(lags)
        self.ridge = float(ridge)
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None

    def fit(self, sequence: np.ndarray) -> "VARBaseline":
        y = _validate_sequence(sequence)
        self.mean_ = y.mean(axis=0)
        centered = y - self.mean_
        design, target = _lagged_design(centered, self.lags)
        self.coef_ = _ridge_solve(design, target, self.ridge)
        return self

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None:
            raise RuntimeError("VARBaseline is not fitted")
        arr = _validate_sequence(context) - self.mean_
        if arr.shape[0] < self.lags:
            raise ValueError("context is shorter than the VAR lag order")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        history = [arr[-lag].copy() for lag in range(1, self.lags + 1)]
        out = np.empty((horizon, arr.shape[1]), dtype=np.float64)
        for step in range(horizon):
            features = np.concatenate([[1.0], *history])
            value = features @ self.coef_
            out[step] = value
            history = [value, *history[:-1]]
        return (out + self.mean_).astype(np.float32)

    def one_step_predictions(self, sequence: np.ndarray) -> np.ndarray:
        """In-sample one-step predictions aligned to ``sequence[lags:]``."""
        if self.coef_ is None or self.mean_ is None:
            raise RuntimeError("VARBaseline is not fitted")
        y = _validate_sequence(sequence)
        design, _ = _lagged_design(y - self.mean_, self.lags)
        return (design @ self.coef_ + self.mean_).astype(np.float32)


class PCAVARBaseline(_Baseline):
    """PCA/common-state projection followed by a VAR in component space."""

    def __init__(self, *, n_components: int = 6, lags: int = 1, ridge: float = 1e-4) -> None:
        if n_components < 1 or lags < 1:
            raise ValueError("n_components and lags must be >= 1")
        self.n_components = int(n_components)
        self.lags = int(lags)
        self.ridge = float(ridge)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, sequence: np.ndarray) -> "PCAVARBaseline":
        y = _validate_sequence(sequence)
        self.mean_ = y.mean(axis=0)
        centered = y - self.mean_
        # Economy SVD is deterministic up to sign; fix signs for reproducibility.
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_components, vt.shape[0], centered.shape[1])
        components = vt[:k].copy()
        for j in range(components.shape[0]):
            idx = int(np.argmax(np.abs(components[j])))
            if components[j, idx] < 0:
                components[j] *= -1.0
        self.components_ = components
        variance = (singular[:k] ** 2) / max(1, centered.shape[0] - 1)
        self.explained_variance_ = variance
        scores = centered @ components.T
        design, target = _lagged_design(scores, self.lags)
        self.coef_ = _ridge_solve(design, target, self.ridge)
        return self

    def _roll_components(self, scores: np.ndarray, horizon: int) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("PCAVARBaseline is not fitted")
        history = [scores[-lag].copy() for lag in range(1, self.lags + 1)]
        out = np.empty((horizon, scores.shape[1]), dtype=np.float64)
        for step in range(horizon):
            features = np.concatenate([[1.0], *history])
            value = features @ self.coef_
            out[step] = value
            history = [value, *history[:-1]]
        return out

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("PCAVARBaseline is not fitted")
        arr = _validate_sequence(context) - self.mean_
        if arr.shape[0] < self.lags:
            raise ValueError("context is shorter than the VAR lag order")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        scores = arr @ self.components_.T
        future = self._roll_components(scores, horizon)
        return (future @ self.components_ + self.mean_).astype(np.float32)

    def one_step_predictions(self, sequence: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCAVARBaseline is not fitted")
        y = _validate_sequence(sequence)
        scores = (y - self.mean_) @ self.components_.T
        design, _ = _lagged_design(scores, self.lags)
        future = design @ self.coef_
        return (future @ self.components_ + self.mean_).astype(np.float32)

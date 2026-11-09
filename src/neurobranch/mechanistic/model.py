"""Masked linear dynamical models used by the mechanistic benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DynamicsModel:
    """One-step linear map ``x(t+1) = A x(t) + b`` with a fixed support."""

    name: str
    A: np.ndarray
    b: np.ndarray
    support: np.ndarray
    ridge: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.A.T + self.b

    def rollout(self, x0: np.ndarray, horizon: int) -> np.ndarray:
        out = np.empty((horizon, x0.size), dtype=np.float64)
        x = np.asarray(x0, dtype=np.float64).copy()
        for h in range(horizon):
            x = self.predict(x)
            out[h] = x
        return out


def fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    observed: np.ndarray,
    support: np.ndarray,
    *,
    ridge: float,
    name: str,
) -> DynamicsModel:
    """Fit one ridge regression per output cell on its supported inputs.

    ``observed[t, j]`` is false when cell ``j`` was not identified in that
    animal.  Those rows are excluded from the loss for output ``j``.  Missing
    input cells are represented by zero after training-only standardisation.
    """
    if x.ndim != 2 or y.shape != x.shape or observed.shape != x.shape:
        raise ValueError("x, y and observed must have the same 2-D shape")
    if support.shape != (x.shape[1], x.shape[1]):
        raise ValueError("support must be square with one row per cell")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and non-negative")

    p = x.shape[1]
    A = np.zeros((p, p), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    for j in range(p):
        rows = observed[:, j]
        cols = support[j]
        if rows.sum() < 2 or not cols.any():
            continue
        xj = x[rows][:, cols]
        yj = y[rows, j]
        gram = xj.T @ xj + ridge * np.eye(xj.shape[1])
        rhs = xj.T @ yj
        try:
            w = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        A[j, cols] = w
        b[j] = float(yj.mean() - xj.mean(axis=0) @ w)
    return DynamicsModel(name=name, A=A, b=b, support=support.copy(), ridge=float(ridge))


def support_for(kind: str, base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Build a model support, keeping a diagonal self-term for every cell."""
    if kind == "dense":
        support = np.ones_like(base, dtype=bool)
    elif kind == "diagonal":
        support = np.eye(base.shape[0], dtype=bool)
    elif kind == "connectome":
        support = base.copy()
    elif kind == "shuffled":
        perm = rng.permutation(base.shape[0])
        support = base[perm][:, perm].copy()
    elif kind == "two_hop":
        support = base.copy()
        frontier = base.astype(np.float64)
        for _ in range(2):
            frontier = (frontier @ base.astype(np.float64)) > 0
            support |= frontier
    else:
        raise ValueError(f"unknown support kind: {kind}")
    np.fill_diagonal(support, True)
    return support

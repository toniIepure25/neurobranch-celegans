"""Causal feature transforms for V15; all features end at the forecast origin."""

from __future__ import annotations

import numpy as np


def _lags(C: int) -> list[int]:
    return [l for l in (1, 2, 4, 8, 16, 32, 64, 128) if l < C]


def feature_names(mode: str, C: int) -> list[str]:
    if mode == "raw":
        return [f"x_lag{l}" for l in range(C)]
    if mode == "multiscale":
        return ([f"lag{l}" for l in _lags(C)] + [f"ma{w}" for w in (2, 4, 8, 16, 32, 64) if w <= C]
                + [f"trend{w}" for w in (4, 8, 16, 32, 64) if 2 * w <= C])
    if mode == "trend":
        return (["lag1", "lag2"] + [f"ma{w}" for w in (2, 4, 8, 16, 32, 64) if w <= C]
                + [f"trend{w}" for w in (4, 8, 16, 32, 64) if 2 * w <= C])
    raise ValueError(mode)


def feature_tensor(x: np.ndarray, mode: str = "raw") -> np.ndarray:
    """Return causal features with shape [n,F,N] relative to the last observation.

    The last observation is added back by the forecaster; features are deviations
    from it.  No feature uses an index at or after the first target frame.
    """
    x = np.asarray(x, float)
    n, C, N = x.shape
    last = x[:, -1:, :]
    cols = []
    if mode == "raw":
        return x - last
    if mode not in ("multiscale", "trend"):
        raise ValueError(mode)
    if mode == "trend":
        lags = [1, 2]
    else:
        lags = _lags(C)
    for lag in lags:
        cols.append(x[:, C - 1 - lag, :] - last[:, 0, :])
    for w in (2, 4, 8, 16, 32, 64):
        if w > C:
            continue
        cols.append(x[:, -w:, :].mean(1) - last[:, 0, :])
    for w in (4, 8, 16, 32, 64):
        if 2 * w > C:
            continue
        recent = x[:, -w:, :].mean(1)
        prior = x[:, -2 * w:-w, :].mean(1)
        cols.append(recent - prior)
    if not cols:
        raise ValueError("no causal features")
    return np.stack(cols, axis=1)


def raw_last(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, float)[:, -1, :]

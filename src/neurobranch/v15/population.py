"""Causal population-history features for V15 residual controls."""

from __future__ import annotations

import numpy as np


def source_features(x: np.ndarray, *, extra_shift: int = 0) -> np.ndarray:
    """Return [n,K,N] causal features for each source neuron.

    Features are values at logarithmically spaced lags and causal moving averages.
    ``extra_shift`` moves the whole source history further into the past; it never
    reads at or beyond the target origin.
    """
    x = np.asarray(x, float)
    n, C, N = x.shape
    s = int(extra_shift)
    cols = []
    for lag in (1, 2, 4, 8, 16, 32, 64):
        idx = C - 1 - lag - s
        cols.append(x[:, idx, :] if idx >= 0 else np.zeros((n, N)))
    for w in (4, 16, 32):
        end = C - s
        if end - w < 0:
            cols.append(np.zeros((n, N)))
        else:
            cols.append(x[:, end - w:end, :].mean(1))
    return np.stack(cols, axis=1)              # [n,K,N]


def target_matrix(x: np.ndarray, target: int, *, extra_shift: int = 0) -> np.ndarray:
    """Flatten all source features but zero the target neuron's own source block."""
    f = source_features(x, extra_shift=extra_shift)   # [n,K,N]
    n, K, N = f.shape
    X = f.transpose(0, 2, 1).reshape(n, N * K).copy()
    X[:, target * K:(target + 1) * K] = 0.0
    return X

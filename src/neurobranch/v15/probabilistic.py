"""Residual covariance candidates for V15 H5 complete laws."""

from __future__ import annotations

import numpy as np


def _sym(S):
    S = 0.5 * (S + S.T)
    return S + 1e-6 * np.eye(S.shape[0])


def fit_covariance(resid: np.ndarray, mode: str, *, shrink: float = 0.2, rank: int = 8):
    """Fit a zero-mean residual covariance and return (mean, covariance)."""
    r = np.asarray(resid, float).reshape(len(resid), -1)
    mu = r.mean(0)
    R = r - mu
    S = np.cov(R, rowvar=False)
    S = 0.5 * (S + S.T)
    H = resid.shape[1]; N = resid.shape[2]
    if mode == "U0_diagonal":
        S = np.diag(np.maximum(np.diag(S), 1e-8))
    elif mode == "U1_horizon_block":
        out = np.zeros_like(S)
        for h in range(H):
            sl = slice(h * N, (h + 1) * N)
            b = np.cov(R[:, sl], rowvar=False)
            b = 0.5 * (b + b.T)
            b = (1 - shrink) * b + shrink * np.diag(np.maximum(np.diag(b), 1e-8))
            out[sl, sl] = b
        S = out
    elif mode == "U2_full":
        S = (1 - shrink) * S + shrink * np.diag(np.maximum(np.diag(S), 1e-8))
    elif mode == "U3_lowrank":
        w, V = np.linalg.eigh(S)
        order = np.argsort(w)[::-1]
        w = np.maximum(w[order][:rank], 0.0); V = V[:, order][:, :rank]
        low = (V * w) @ V.T
        S = (1 - shrink) * low + shrink * np.diag(np.maximum(np.diag(S), 1e-8))
    else:
        raise ValueError(mode)
    return mu, _sym(S)


def sample_law(mean, cov, rng, size=64):
    return rng.multivariate_normal(mean, cov, size=size, check_valid="raise")

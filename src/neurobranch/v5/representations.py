"""V5 representations: feature maps that can be scored at matched budgets.

The point of this module is that every representation is used the same way -- as a feature map from a causal history
window to a prediction -- so the comparison measures the representation and not the downstream estimator.

    delay(m)    the last m frames of the panel, concatenated                (m K features)
    pca(r)      delay(8) projected onto its top-r variance directions       (r features)
    psr(r)      delay(8) projected onto the top-r directions of the *predictive* map: the left singular vectors of
                the ridge regression from the lag window to the multi-horizon future. This is a linear predictive
                state representation in the sense of predictive-subspace identification, not a variance compression.

`r` is the representation size; comparisons at equal `r` are budget-matched in features, and the parameter count of
the downstream ridge is reported alongside.
"""

from __future__ import annotations

import numpy as np


def lag_window(X: np.ndarray, m: int, h: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Rows: [x_t, x_{t-1}, ..., x_{t-m+1}] flattened; targets x_{t+h}."""
    T, K = X.shape
    L = T - m - h + 1
    if L <= 5:
        return np.empty((0, m * K)), np.empty((0, K))
    A = np.empty((L, m * K))
    for j in range(m):
        A[:, j * K:(j + 1) * K] = X[m - 1 - j:m - 1 - j + L]
    return A, X[m + h - 1:m + h - 1 + L]


def future_window(X: np.ndarray, m: int, h: int, W: int) -> np.ndarray:
    """Stacked future: rows aligned with lag_window, columns x_{t+h}, ..., x_{t+h+W-1}."""
    T, K = X.shape
    L = T - m - h - W + 2
    Y = np.empty((L, K * W))
    for w in range(W):
        Y[:, w * K:(w + 1) * K] = X[m + h - 1 + w:m + h - 1 + w + L]
    return Y


def pca_basis(A: np.ndarray, r: int) -> np.ndarray:
    mu = A.mean(axis=0)
    U, s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    return Vt[:min(r, len(s))].T


def psr_basis(A: np.ndarray, Y: np.ndarray, r: int, lam: float = 1e-6) -> np.ndarray:
    """Whitened reduced-rank basis: top generalised eigenvectors of (A^T Y Y^T A) against (A^T A).

    A is the feature window, Y the (possibly stacked) future window. Returns a (d, r) projection.
    """
    n = A.shape[0]
    mu = A.mean(axis=0)
    An = A - mu
    Yn = Y - Y.mean(axis=0)
    C = (An.T @ An) / n + lam * np.eye(An.shape[1])
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-8)
    Cih = (V / np.sqrt(w)) @ V.T
    M = Cih @ ((An.T @ Yn) @ (Yn.T @ An) / (n * n)) @ Cih
    M = 0.5 * (M + M.T)
    e, U = np.linalg.eigh(M)
    idx = np.argsort(e)[::-1][:min(r, len(e))]
    return Cih @ U[:, idx]


def ridge_multi(A: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = A.mean(axis=0)
    An = A - mu
    ym = Y.mean(axis=0)
    G = An.T @ An + lam * np.eye(An.shape[1])
    W = np.linalg.solve(G, An.T @ (Y - ym))
    return W, mu, ym


def _cov(resid: np.ndarray, shrink: float = 0.10, floor: float = 0.01) -> np.ndarray:
    C = np.cov(resid.T)
    C = np.atleast_2d(C)
    C = (1 - shrink) * C + shrink * np.diag(np.diag(C))
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, floor * np.mean(np.abs(w)) + 1e-9)
    return (V * w) @ V.T


def t_nll(e: np.ndarray, C: np.ndarray, df: float = 5.0) -> float:
    """Mean Student-t NLL per frame per target with fixed scale C."""
    k = e.shape[1]
    Ci = np.linalg.inv(C)
    _, logdet = np.linalg.slogdet(C)
    quad = np.einsum('ij,jk,ik->i', e, Ci, e)
    from math import lgamma, log, pi
    const = lgamma((df + k) / 2) - lgamma(df / 2) - 0.5 * k * log(df * pi) - 0.5 * logdet
    return float(np.mean(const - 0.5 * (df + k) * np.log1p(quad / df)) / k * -1.0)


def feature_target_windows(X: np.ndarray, feat_idx, tgt_idx, m: int, h: int):
    """Feature rows from all feat_idx columns, target rows from tgt_idx columns, aligned on the same future frame."""
    A, _ = lag_window(X[:, feat_idx], m, h)
    _, Y = lag_window(X[:, tgt_idx], m, h)
    n = min(A.shape[0], Y.shape[0])
    return A[:n], Y[:n]


def score_representation(train_blocks, valid_blocks, test_blocks, feat_idx, tgt_idx, m: int, h: int,
                         kind: str, r: int, lam: float = 10.0, shrink: float = 0.10):
    """Fit basis and ridge on training data; return per-target MSE and heavy-tailed NLL on the test blocks."""
    As, Ys = [], []
    for X in train_blocks:
        A, Y = feature_target_windows(X, feat_idx, tgt_idx, m, h)
        if len(A):
            As.append(A)
            Ys.append(Y)
    A, Y = np.vstack(As), np.vstack(Ys)
    if kind == 'delay':
        P = np.eye(A.shape[1])
    elif kind == 'pca':
        P = pca_basis(A, r)
    elif kind == 'psr':
        Wf = 4
        Yf = np.vstack([future_window(X[:, feat_idx], m, h, Wf)
                        for X in train_blocks if len(X) > m + h + Wf])
        n = min(A.shape[0], Yf.shape[0])
        P = psr_basis(A[:n], Yf[:n], r, lam)
    else:
        raise ValueError(kind)
    F = A @ P
    W, mu, ym = ridge_multi(F, Y, lam)
    C = _cov(Y - ((F - mu) @ W + ym), shrink)
    mses, nlls = [], []
    for X in test_blocks:
        A2, Y2 = feature_target_windows(X, feat_idx, tgt_idx, m, h)
        if len(A2) < 5:
            continue
        pred = ((A2 @ P) - mu) @ W + ym
        e = Y2 - pred
        mses.append(float(np.mean(e ** 2)))
        nlls.append(t_nll(e, C))
    return {'mse': float(np.mean(mses)), 'mse_median': float(np.median(mses)),
            'nll_t': float(np.mean(nlls)), 'n_features': int(A.shape[1]), 'rep_dim': int(P.shape[1]),
            'n_blocks': len(mses)}

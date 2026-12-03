"""V5 panel models: direct multi-horizon prediction at a matched selection budget.

One estimator, several feature sets, so that the population-scaling curve measures the *information* in extra neurons
rather than a difference between code paths:

    M0    own lags of each target only                (2 p features per target)
    M0q   same means, full target innovation covariance  (the covariance is where the instantaneous population
          information lives; this is V4's best model)
    M1    full panel lag window                        (p K features)
    M2    full panel lag window, coefficient matrix truncated to rank r
    M3    top-k principal components of the panel lag window

All are fitted by ridge on pooled per-recording lag matrices with a fixed lambda grid, scored by Gaussian NLL per
frame per target with a shrunk residual covariance. Nothing is selected on the test block.
"""

from __future__ import annotations

import numpy as np


def lag_matrix(X: np.ndarray, p: int, h: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Features at t (lags of X) and targets at t + h. Returns (A, Y, first_valid_index)."""
    T, K = X.shape
    L = T - p - h + 1
    if L <= 10:
        return np.empty((0, p * K)), np.empty((0, K)), p
    A = np.empty((L, p * K))
    for j in range(p):
        A[:, j * K:(j + 1) * K] = X[p - 1 - j:p - 1 - j + L]
    Y = X[p + h - 1:p + h - 1 + L]
    return A, Y, p


def own_lag_matrix(X: np.ndarray, p: int, h: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    T = X.shape[0]
    L = T - p - h + 1
    A = np.empty((L, p))
    for j in range(p):
        A[:, j] = X[p - 1 - j:p - 1 - j + L, target]
    return A, X[p + h - 1:p + h - 1 + L, target]


def ridge(A: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    d = A.shape[1]
    G = A.T @ A + lam * np.eye(d)
    return np.linalg.solve(G, A.T @ Y)


def truncate(W: np.ndarray, rank: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    r = min(rank, len(s))
    return (U[:, :r] * s[:r]) @ Vt[:r]


def shrink_cov(resid: np.ndarray, frac: float = 0.10) -> np.ndarray:
    C = np.cov(resid.T) if resid.shape[0] > resid.shape[1] else np.diag(resid.var(axis=0))
    C = np.atleast_2d(C)
    C = (1 - frac) * C + frac * np.diag(np.diag(C))
    return C + 1e-9 * np.eye(C.shape[0])


def gauss_nll(pred: np.ndarray, truth: np.ndarray, cov: np.ndarray) -> float:
    """Mean Gaussian NLL per frame per target: the joint NLL divided by the number of targets."""
    d = truth - pred
    n, k = truth.shape
    Ci = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(cov)
    quad = np.einsum('ij,jk,ik->i', d, Ci, d)
    return float(np.mean(0.5 * (quad + logdet + k * np.log(2 * np.pi))) / k)


class PanelModel:
    """kind in {'M0','M0q','M1','M2','M3'}; targets are indices into the panel."""

    def __init__(self, kind: str, p: int = 2, h: int = 1, lam: float = 10.0,
                 rank: int | None = None, k: int | None = None):
        self.kind, self.p, self.h, self.lam, self.rank, self.k = kind, p, h, lam, rank, k

    def fit(self, blocks: list[np.ndarray], targets: list[int]):
        self.targets = list(targets)
        if self.kind in ('M0', 'M0q'):
            As, Ys = [], []
            for X in blocks:
                for j in self.targets:
                    A, y = own_lag_matrix(X, self.p, self.h, j)
                    if len(A):
                        As.append(A)
                        Ys.append(y)
            A, y = np.vstack(As), np.concatenate(Ys)
            self.w = ridge(A, y, self.lam)                      # (p,) applied per target
            R = [self._resid_matrix(X) for X in blocks]
            C = np.vstack(R)
            if self.kind == 'M0q':
                self.Q = shrink_cov(C)
            else:                                     # M0: each target's own innovation variance only
                self.Q = np.diag(C.var(axis=0) + 1e-9)
            return self
        A, Y = self._stack(blocks)
        self.mu = A.mean(axis=0)
        self.sd = A.std(axis=0) + 1e-9
        An = (A - self.mu) / self.sd
        self.ym = Y.mean(axis=0)
        if self.kind == 'M3':
            U, s, Vt = np.linalg.svd(An, full_matrices=False)
            k = min(self.k or 8, len(s))
            self.P = Vt[:k].T                                    # (d, k) projection
            F = An @ self.P
            self.W = ridge(F, Y - self.ym, self.lam)
        else:
            self.W = ridge(An, Y - self.ym, self.lam)
            if self.kind == 'M2':
                self.W = truncate(self.W, self.rank or 8)
        R = [self._resid_matrix(X) for X in blocks]
        C = np.vstack(R)
        self.Q = shrink_cov(C) if self.kind in ('M1', 'M2', 'M3') else np.diag(C.var(axis=0) + 1e-9)
        return self

    def _stack(self, blocks):
        As, Ys = [], []
        for X in blocks:
            A, Y, _ = lag_matrix(X, self.p, self.h)
            if len(A):
                As.append(A)
                Ys.append(Y[:, self.targets])
        return np.vstack(As), np.vstack(Ys)

    def _resid_matrix(self, X: np.ndarray) -> np.ndarray:
        pred, truth = self.predict(X)
        return truth - pred

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.kind in ('M0', 'M0q'):
            preds, truths = [], []
            n = None
            for j in self.targets:
                A, y = own_lag_matrix(X, self.p, self.h, j)
                preds.append(A @ self.w)
                truths.append(y)
                n = len(y)
            return np.column_stack(preds), np.column_stack(truths)
        A, Y, _ = lag_matrix(X, self.p, self.h)
        An = (A - self.mu) / self.sd
        if self.kind == 'M3':
            pred = (An @ self.P) @ self.W + self.ym
        else:
            pred = An @ self.W + self.ym
        return pred, Y[:, self.targets]


class BlockRidgePanel:
    """Per-target blockwise ridge: own lags vs population lags, with separate penalties.

    kind 'M1g' only. `lam_pop` = inf reproduces the independent AR; `lam_pop` = 0 is an unpenalised population VAR.
    """

    def __init__(self, p: int = 2, h: int = 1, lam_own: float = 10.0, lam_pop: float = 10.0):
        self.p, self.h, self.lam_own, self.lam_pop = p, h, lam_own, lam_pop

    def fit(self, blocks: list[np.ndarray], targets: list[int]):
        self.targets = list(targets)
        As, Ys = [], []
        for X in blocks:
            A, Y, _ = lag_matrix(X, self.p, self.h)
            if len(A):
                As.append(A)
                Ys.append(Y[:, self.targets])
        A, Y = np.vstack(As), np.vstack(Ys)
        self.mu, self.sd = A.mean(axis=0), A.std(axis=0) + 1e-9
        An = (A - self.mu) / self.sd
        self.ym = Y.mean(axis=0)
        K = A.shape[1] // self.p
        self.W = np.empty((An.shape[1], len(self.targets)))
        for j, c in enumerate(self.targets):
            d = np.full(An.shape[1], float(self.lam_pop))
            for lag in range(self.p):
                d[lag * K + c] = float(self.lam_own)
            G = An.T @ An + np.diag(d)
            self.W[:, j] = np.linalg.solve(G, An.T @ (Y[:, j] - self.ym[j]))
        R = np.vstack([self._resid(X) for X in blocks])
        self.Q = shrink_cov(R)
        return self

    def _pred(self, X):
        A, Y, _ = lag_matrix(X, self.p, self.h)
        return ((A - self.mu) / self.sd) @ self.W + self.ym, Y[:, self.targets]

    def _resid(self, X):
        pred, truth = self._pred(X)
        return truth - pred

    def predict(self, X):
        return self._pred(X)

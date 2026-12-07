"""Predictive-state representations for V4 Workstream A.

Every representation follows the same protocol, which is what makes the comparison meaningful:

    rep = SomeState(**kwargs).fit(X_train)      # X_train: (T, N) frames x neurons, training prefix only
    Z = rep.transform(X)                        # (T, d) state at each frame, using only frames <= t

`transform` never uses a frame later than the one it describes, so a representation cannot leak the future into
its own state. Dimensions are chosen by a held-out predictive criterion in the experiment script, never by
explained variance, because the question is predictive sufficiency rather than reconstruction.

All implementations are linear and closed form on purpose: the directive defers nonlinear predictive encoders
until strong linear baselines exist, and a linear representation that already saturates the available predictive
information is the more interesting result.
"""

from __future__ import annotations

import numpy as np


def _delay(X: np.ndarray, memory: int) -> np.ndarray:
    """Stack `memory` frames: row t holds [x_t, x_{t-1}, ..., x_{t-memory+1}], padded with x_0 at the start."""
    T, N = X.shape
    Z = np.zeros((T, N * memory))
    for k in range(memory):
        if k == 0:
            Z[:, :N] = X
        else:
            Z[k:, k * N:(k + 1) * N] = X[: T - k]
            Z[:k, k * N:(k + 1) * N] = X[0]
    return Z


class Representation:
    name = 'base'

    def fit(self, X: np.ndarray) -> 'Representation':  # pragma: no cover - interface
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def dim(self) -> int:  # pragma: no cover - interface
        raise NotImplementedError


class RawState(Representation):
    """R0: the current frame. The single-lag baseline every representation must beat."""

    name = 'raw'

    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-9
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd

    @property
    def dim(self):
        return self.mu.size


class DelayState(Representation):
    """R1: delay-coordinate embedding with memory k."""

    def __init__(self, memory: int = 4):
        self.memory = memory
        self.name = f'delay{memory}'

    def fit(self, X):
        Z = _delay(X, self.memory)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        return self

    def transform(self, X):
        return (_delay(X, self.memory) - self.mu) / self.sd

    @property
    def dim(self):
        return self.mu.size


class PCAState(Representation):
    """R2: PCA of the delay embedding. Dimension is chosen by the caller on predictive grounds."""

    def __init__(self, memory: int = 8, dim: int = 4):
        self.memory, self.d = memory, dim
        self.name = f'pca_k{memory}_d{dim}'

    def fit(self, X):
        Z = _delay(X, self.memory)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Zc = (Z - self.mu) / self.sd
        U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        self.V = Vt[: min(self.d, len(S))].T   # effective dimension cannot exceed the embedding rank
        return self

    def transform(self, X):
        Z = (_delay(X, self.memory) - self.mu) / self.sd
        return Z @ self.V

    @property
    def dim(self):
        return self.V.shape[1]


class ReducedRankState(Representation):
    """R3: reduced-rank regression of the future window on the past window.

    The state is the past window projected onto the rank-r subspace that is *predictive* of the future, which is
    the operational definition of a predictive state. The future window width is a design choice recorded in the
    name; nothing about the future enters `transform`.
    """

    def __init__(self, memory: int = 8, horizon: int = 1, width: int = 5, rank: int = 4):
        self.memory, self.h, self.width, self.rank = memory, horizon, width, rank
        self.name = f'rrr_k{memory}_h{horizon}_r{rank}'

    def _pairs(self, Z):
        T = Z.shape[0]
        past = Z[: T - self.h - self.width + 1]
        fut = np.stack([Z[self.h + i: self.h + i + past.shape[0]] for i in range(self.width)], axis=1)
        return past, fut.reshape(past.shape[0], -1)

    def fit(self, X):
        Z = _delay(X, self.memory)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Zc = (Z - self.mu) / self.sd
        past, fut = self._pairs(Zc)
        Sxy = past.T @ fut / max(len(past) - 1, 1)
        U, S, Vt = np.linalg.svd(Sxy, full_matrices=False)
        r = min(self.rank, len(S))
        self.V = U[:, :r]
        return self

    def transform(self, X):
        Z = (_delay(X, self.memory) - self.mu) / self.sd
        return Z @ self.V

    @property
    def dim(self):
        return self.rank


class CCAState(Representation):
    """R4: canonical correlation analysis between past and future windows.

    The state is the past window's canonical variates; the pairs are the directions of maximal past-future
    correlation, i.e. the directions that carry predictive information by construction.

    Caveat recorded from the smoke test: on strongly autocorrelated data (a one-pole filter at gamma = 0.9, or
    real calcium traces) the leading canonical correlations sit at or near 1.0, because a lag-1 future is almost
    a linear function of the 8-lag past. That is a property of the data, not a bug, but it means the canonical
    correlations themselves carry no information about how many pairs are *usefully* predictive; the dimension
    must be chosen on held-out prediction, which is what the Phase 1 experiment does.
    """

    def __init__(self, memory: int = 8, horizon: int = 1, width: int = 5, rank: int = 4, ridge: float = 1e-3):
        self.memory, self.h, self.width, self.rank, self.ridge = memory, horizon, width, rank, ridge
        self.name = f'cca_k{memory}_h{horizon}_r{rank}'

    def _pairs(self, Z):
        T = Z.shape[0]
        past = Z[: T - self.h - self.width + 1]
        fut = np.stack([Z[self.h + i: self.h + i + past.shape[0]] for i in range(self.width)], axis=1)
        return past, fut.reshape(past.shape[0], -1)

    def fit(self, X):
        Z = _delay(X, self.memory)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Zc = (Z - self.mu) / self.sd
        past, fut = self._pairs(Zc)
        n = len(past)
        Sxx = past.T @ past / n + self.ridge * np.eye(past.shape[1])
        Syy = fut.T @ fut / n + self.ridge * np.eye(fut.shape[1])
        Sxy = past.T @ fut / n
        # whiten both sides, then SVD of the cross-correlation
        ev, EV = np.linalg.eigh(Sxx)
        Wx = EV @ np.diag(ev ** -0.5) @ EV.T
        ev2, EV2 = np.linalg.eigh(Syy)
        Wy = EV2 @ np.diag(ev2 ** -0.5) @ EV2.T
        M = Wx.T @ Sxy @ Wy
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        r = min(self.rank, len(S))
        self.V = Wx @ U[:, :r]
        self.canonical_correlations = S[:r]
        return self

    def transform(self, X):
        Z = (_delay(X, self.memory) - self.mu) / self.sd
        return Z @ self.V

    @property
    def dim(self):
        return self.rank


class SubspaceIDState(Representation):
    """R5: subspace identification (N4SID-equivalent state sequence).

    The Kalman state sequence of a linear stochastic system is estimated from the oblique projection of future
    block rows onto past block rows; its SVD gives the state up to a nonsingular transform. This is the
    `Gamma_n`-based state, `Z_t = U_n^T W_p`, with the observability matrix recovered from an SVD of the
    projection.
    """

    def __init__(self, memory: int = 8, horizon: int = 1, order: int = 4):
        self.memory, self.h, self.order = memory, horizon, order
        self.name = f'n4sid_k{memory}_n{order}'

    def fit(self, X):
        Z = _delay(X, self.memory)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Zc = (Z - self.mu) / self.sd
        T = Zc.shape[0]
        n_rows = T - self.h - self.memory + 1
        fut = np.stack([Zc[self.h + i: self.h + i + n_rows] for i in range(self.memory)], axis=1)
        fut = fut.reshape(fut.shape[0], -1)
        past = Zc[:n_rows]
        n = min(len(past), len(fut))
        Sxy = past[:n].T @ fut[:n] / n
        U, S, Vt = np.linalg.svd(Sxy, full_matrices=False)
        r = min(self.order, len(S))
        self.U, self.S = U[:, :r], S[:r]
        self.W = U[:, :r] * np.sqrt(S[:r])   # state = W^T past, scaled like a Kalman state estimate
        return self

    def transform(self, X):
        Z = (_delay(X, self.memory) - self.mu) / self.sd
        return Z @ self.W

    @property
    def dim(self):
        return self.order


class DynamicFactorState(Representation):
    """R6: dynamic factor model -- PCA factors of the current frame, then a VAR(1) on the factors.

    The state is the factor at time t; the VAR is fitted only to make the latent dimension comparable in meaning
    to the state-space models (it does not change the state, and is recorded for diagnostics).
    """

    def __init__(self, dim: int = 4, lag: int = 1):
        self.d, self.lag = dim, lag
        self.name = f'dfm_d{dim}'

    def fit(self, X):
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-9
        Xc = (X - self.mu) / self.sd
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.V = Vt[: min(self.d, len(S))].T
        F = Xc @ self.V
        k = F.shape[1]
        if self.lag == 1:
            A = np.linalg.solve(F[:-1].T @ F[:-1] + 1e-3 * np.eye(k), F[:-1].T @ F[1:])
            self.A = A.T
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd) @ self.V

    @property
    def dim(self):
        return self.V.shape[1]


class PredictiveState(Representation):
    """R7: predictive-state representation -- the state IS the predicted future window.

    `transform(X)[t]` is the ridge prediction of frames t+h ... t+h+width-1 from the past window ending at t. This
    is the PSR definition in its simplest linear form: a state is sufficient exactly when it is all that is needed
    to predict future observations.
    """

    def __init__(self, memory: int = 8, horizon: int = 1, width: int = 5, rank: int = 5, ridge: float = 10.0):
        self.memory, self.h, self.width, self.rank, self.ridge = memory, horizon, width, rank, ridge
        self.name = f'psr_k{memory}_h{horizon}_w{width}'

    def fit(self, X):
        Z = _delay(X, self.memory)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Zc = (Z - self.mu) / self.sd
        T = Zc.shape[0]
        past = Zc[: T - self.h - self.width + 1]
        fut = np.stack([Zc[self.h + i: self.h + i + past.shape[0]] for i in range(self.width)], axis=1)
        fut2 = fut.reshape(past.shape[0], -1)
        # fewer predictive features than future targets: project the prediction through a rank-r basis of futures
        Uf, Sf, Vtf = np.linalg.svd(fut2, full_matrices=False)
        r = min(self.rank, len(Sf))
        B = Vtf[:r].T           # future-space basis: (width * N, r)
        Y = fut2 @ B            # (n_rows, r) reduced future targets
        self.W = np.linalg.solve(past.T @ past + self.ridge * np.eye(past.shape[1]), past.T @ Y)
        return self

    def transform(self, X):
        Z = (_delay(X, self.memory) - self.mu) / self.sd
        return Z @ self.W

    @property
    def dim(self):
        return self.rank


AVAILABLE = {
    'raw': lambda: RawState(),
    'delay': lambda k=4: DelayState(k),
    'pca': lambda k=8, d=4: PCAState(k, d),
    'rrr': lambda k=8, h=1, r=4: ReducedRankState(k, h, 5, r),
    'cca': lambda k=8, h=1, r=4: CCAState(k, h, 5, r),
    'n4sid': lambda k=8, n=4: SubspaceIDState(k, 1, n),
    'dfm': lambda d=4: DynamicFactorState(d),
    'psr': lambda k=8, h=1, w=5: PredictiveState(k, h, w),
}

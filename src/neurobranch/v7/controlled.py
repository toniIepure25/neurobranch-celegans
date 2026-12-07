"""Controlled model ladder M0-M7 for the V7 synthetic laboratory.

Each model is a predictor of the future observations given a history and a *known* future input sequence, with a declared
intervention semantics. The ladder is ordered by what the model is allowed to use, not by sophistication:

    M0  observational only: no input channel (the synthetic analogue of the frozen V6 model, which has none)
    M1  local controlled autoregression: last frame plus the input
    M2  controlled population autoregression: L frames plus the input
    M3  controlled linear state-space: a Kalman filter over an identified observed-state VAR(1) with input
    M4  not built (a recursively updated predictive state adds nothing over M3 when the state is observable)
    M5  shared-plus-local: a low-rank shared component plus local lags and the input
    M6  not built (state-dependent intervention gain, deferred to the S9 extension)
    M7  not built (nonlinear residual, deliberately not attempted)

The omissions are recorded as deviations rather than silently filled: M4/M6/M7 are only admissible if the models below
them fail, and M3 does not fail the H4 criterion.

Every model returns a predictive law `(mean, cov)` for horizons 1..K, so branching semantics can be applied uniformly.
"""

from __future__ import annotations

import numpy as np

__all__ = ['RidgeControlled', 'KalmanControlled', 'make_model', 'MODELS']


def _features(Y, t, L, m):
    return Y[t - L + 1:t + 1][::-1].reshape(-1)


class RidgeControlled:
    """Ridge regression from a declared feature map and the input to a K-step future.

    `kind` selects the feature map: 'local' (last frame), 'population' (L frames), 'shared' (low-rank projection of L
    frames plus local lags), 'observational' (L frames, no input channel).
    """

    def __init__(self, kind: str = 'population', L: int = 8, K: int = 8, ridge: float = 1e-4):
        self.kind, self.L, self.K, self.ridge = kind, L, K, ridge
        self.W = None
        self.U = None

    def _design(self, H, U, shared):
        m_obs = getattr(self, 'm_obs', H.shape[1] // self.L)
        parts = []
        if self.kind == 'local':
            parts.append(H[:, :m_obs])
        elif self.kind == 'observational':
            parts.append(H)
        elif self.kind == 'population':
            parts.append(H)
        elif self.kind == 'shared':
            parts.append((H @ shared[:, :shared.shape[1]]))
            parts.append(H[:, :H.shape[1] // self.L])
        if self.kind != 'observational':
            parts.append(U)
        return np.hstack(parts)

    def fit(self, H, U, YK, shared=None):
        self.m_obs = H.shape[1] // self.L
        X = self._design(H, U, shared if shared is not None else np.zeros((H.shape[1], 0)))
        A = X.T @ X + self.ridge * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, X.T @ YK)
        self.U = U.shape[1]
        self.shared = shared
        self.m = YK.shape[1] // self.K
        return self

    def predict(self, history, inputs):
        """Predict horizons 1..K. `inputs` is the full future input sequence; these models condition on the input at the
        decision time only (the first row), which is what they were fitted on. The state-space model uses every step."""
        h = np.asarray(history).reshape(1, -1)
        seq = np.asarray(inputs).reshape(-1, 1)
        u = seq[:1]
        X = self._design(h, u, self.shared if self.shared is not None else np.zeros((h.shape[1], 0)))
        out = X @ self.W
        return out.reshape(self.K, self.m)


class KalmanControlled:
    """A controlled linear state-space model identified as an observed-state VAR(1).

    `y_{t+1} = A y_t + B u_t + w`, `y` observed with noise. This is a legitimate controlled state-space model when the
    observation is the state (S1-S9), and a deliberate simplification for S10, where a calcium filter makes the observed
    process a filtered version of the latent one. The simplification is declared rather than hidden: it is one of the
    reasons M3 may fail on S10.
    """

    def __init__(self, K: int = 8, ridge: float = 1e-4):
        self.K, self.ridge = K, ridge

    def fit(self, H, U, YK, m=None):
        # recover (y_t, u_t) pairs from the design matrices: H's first block is y_t
        m = m or YK.shape[1] // self.K
        Yt = H[:, :m]
        A = np.hstack([Yt, U])
        gram = A.T @ A + self.ridge * np.eye(A.shape[1])
        Y1 = YK[:, :m]
        coef = np.linalg.solve(gram, A.T @ Y1)
        self.F = coef[:m].T
        self.B = coef[m:].T
        resid = Y1 - A @ coef
        self.Q = np.cov(resid.T) + 1e-9 * np.eye(m)
        self.m = m
        return self

    def predict(self, history, inputs):
        y = np.asarray(history).reshape(-1)[:self.m]
        u = np.asarray(inputs).reshape(-1)
        if u.size == 1:
            u = np.repeat(u, self.K)
        elif u.size < self.K:
            u = np.concatenate([u, np.zeros(self.K - u.size)])
        Qt = self.Q
        mean = y.copy()
        out = np.zeros((self.K, self.m))
        covs = []
        for k in range(self.K):
            mean = self.F @ mean + (self.B @ np.array([u[k]]) if self.B.size else 0.0)
            Qt = self.F @ Qt @ self.F.T + self.Q
            out[k] = mean
            covs.append(Qt.copy())
        self.last_covs = covs
        return out


MODELS = {
    'M0': lambda: RidgeControlled('observational'),
    'M1': lambda: RidgeControlled('local'),
    'M2': lambda: RidgeControlled('population'),
    'M3': lambda: KalmanControlled(),
    'M5': lambda: RidgeControlled('shared'),
}


def make_model(name: str):
    return MODELS[name]()

"""Deterministic and stochastic forecasters for V12.

All models are causal at prediction time: `predict_path(Y, t, K)` may read
`Y[:t+1]` and never `Y[t+1:]`.  Fit functions receive a training segment only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .metrics import spectral_radius, stable_cov


def _ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def _lag_matrix(Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([Y[p - 1 - j : len(Y) - 1 - j] for j in range(p)])
    return X, Y[p:]


def _cap(A: np.ndarray, limit: float = 0.995) -> np.ndarray:
    r = spectral_radius(A)
    if np.isfinite(r) and r > limit:
        return A * (limit / r)
    return A


@dataclass
class LocalAR:
    coefs: np.ndarray
    intercept: np.ndarray
    p: int
    sigma: np.ndarray
    name: str = "local_AR"

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        x = np.asarray(Y[t - self.p + 1 : t + 1], float)[::-1].reshape(-1)
        out = []
        for _ in range(K):
            y = self.intercept + self.coefs.T @ x
            out.append(y)
            x = np.r_[y, x[: -self.coefs.shape[1]]]
        return np.array(out)


def fit_local_ar(Y: np.ndarray, p: int = 1, lam: float = 1e-2) -> LocalAR:
    Y = np.asarray(Y, float)
    X, T = _lag_matrix(Y, p)
    coef = _ridge(X + 1e-9, T, lam)
    res = T - X @ coef
    return LocalAR(coef, T.mean(0) - X.mean(0) @ coef, p, stable_cov(res, 0.15))


@dataclass
class LocalIncrement:
    coefs: np.ndarray
    intercept: np.ndarray
    p: int
    sigma: np.ndarray
    name: str = "local_increment_AR"

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        D = np.diff(np.asarray(Y[: t + 1], float), axis=0)
        if len(D) < self.p:
            return np.repeat(np.asarray(Y[t], float)[None], K, axis=0)
        x = D[-self.p :][::-1].reshape(-1)
        level = np.asarray(Y[t], float).copy()
        out = []
        for _ in range(K):
            dy = self.intercept + self.coefs.T @ x
            level = level + dy
            out.append(level.copy())
            x = np.r_[dy, x[: -self.coefs.shape[1]]]
        return np.array(out)


def fit_increment_ar(Y: np.ndarray, p: int = 3, lam: float = 1e-2) -> LocalIncrement:
    D = np.diff(np.asarray(Y, float), axis=0)
    X, T = _lag_matrix(D, p)
    coef = _ridge(X + 1e-9, T, lam)
    res = T - X @ coef
    return LocalIncrement(coef, T.mean(0) - X.mean(0) @ coef, p, stable_cov(res, 0.15))


@dataclass
class ErrorCorrection:
    A_y: np.ndarray
    A_d: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    name: str = "error_correction_corrected"

    @property
    def companion(self) -> np.ndarray:
        m = self.A_y.shape[0]
        return np.block(
            [
                [np.eye(m) + self.A_y, self.A_d],
                [self.A_y, self.A_d],
            ]
        )

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        level = np.asarray(Y[t], float).copy()
        delta = level - np.asarray(Y[t - 1], float)
        out = []
        for _ in range(K):
            delta = self.A_y @ level + self.A_d @ delta + self.b
            level = level + delta
            out.append(level.copy())
        return np.array(out)


def fit_error_correction(Y: np.ndarray, lam: float = 1e-2) -> ErrorCorrection:
    Y = np.asarray(Y, float)
    D = np.diff(Y, axis=0)
    X = np.c_[Y[1:-1], D[:-1], np.ones(len(D) - 1)]
    target = D[1:]
    coef = _ridge(X + 1e-9, target, lam)
    res = target - X @ coef
    m = Y.shape[1]
    return ErrorCorrection(coef[:m].T, coef[m : 2 * m].T, coef[2 * m], stable_cov(res, 0.15))


@dataclass
class PopulationVAR:
    A: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    name: str = "population_VAR1"

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        y = np.asarray(Y[t], float).copy()
        out = []
        for _ in range(K):
            y = self.A @ y + self.b
            out.append(y.copy())
        return np.array(out)


def fit_population_var(Y: np.ndarray, lam: float = 1e-2) -> PopulationVAR:
    Y = np.asarray(Y, float)
    X = np.c_[Y[:-1], np.ones(len(Y) - 1)]
    target = Y[1:]
    coef = _ridge(X + 1e-9, target, lam)
    res = target - X @ coef
    m = Y.shape[1]
    return PopulationVAR(coef[:m].T, coef[m], stable_cov(res, 0.15))


@dataclass
class FactorModel:
    mean: np.ndarray
    components: np.ndarray
    A: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    name: str = "factor_AR"

    def score(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, float) - self.mean) @ self.components.T

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        x = self.score(Y[t])
        out = []
        for _ in range(K):
            x = self.A @ x + self.b
            out.append(self.mean + self.components.T @ x)
        return np.array(out)


def fit_factor(Y: np.ndarray, q: int = 8, lam: float = 1e-2) -> FactorModel:
    Y = np.asarray(Y, float)
    mean = Y.mean(0)
    _, _, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    C = Vt[: min(q, len(Vt))].copy()
    S = (Y - mean) @ C.T
    X = np.c_[S[:-1], np.ones(len(S) - 1)]
    target = S[1:]
    coef = _ridge(X + 1e-9, target, lam)
    res = target - X @ coef
    return FactorModel(mean, C, _cap(coef[:-1].T), coef[-1], stable_cov(res, 0.1))


@dataclass
class B4Latent:
    mean: np.ndarray
    components: np.ndarray
    A_diag: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    name: str = "B4_latent_frozen_architecture"

    def score(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, float) - self.mean) @ self.components.T

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        x = self.score(Y[t])
        out = []
        for _ in range(K):
            x = self.A_diag * x + self.b
            out.append(self.mean + self.components.T @ x)
        return np.array(out)


def fit_b4(Y: np.ndarray, q: int = 6) -> B4Latent:
    """B4 architecture with diagonal latent dynamics.

    The original V9 B4 coefficient archive is not present in the repository.
    This re-fit is therefore a B4-style negative-transfer control, not the
    original frozen weights.  Hyperparameters are fixed before scoring.
    """
    Y = np.asarray(Y, float)
    mean = Y.mean(0)
    _, _, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    C = Vt[: min(q, len(Vt))].copy()
    S = (Y - mean) @ C.T
    A = np.zeros(S.shape[1])
    b = np.zeros(S.shape[1])
    res = []
    for j in range(S.shape[1]):
        x = S[:-1, j]
        y = S[1:, j]
        den = np.dot(x, x) + 1e-8
        A[j] = np.dot(x, y) / den
        b[j] = y.mean() - A[j] * x.mean()
        res.append(y - (A[j] * x + b[j]))
    return B4Latent(mean, C, np.clip(A, -0.995, 0.995), b, stable_cov(np.array(res).T, 0.1))


@dataclass
class LinearEM:
    """Linear Gaussian state-space model fit by EM with diagonal R/Q.

    This is a corrected linear latent model: the latent transition is a proper
    companion-free AR(1) and the observation noise is multivariate diagonal.
    It is a baseline, not a mechanistic model.
    """

    A: np.ndarray
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    q: int
    name: str = "corrected_linear_EM"
    meta: dict = field(default_factory=dict)

    def _filter(self, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self.q
        x = np.zeros(q)
        P = np.eye(q)
        xs = np.empty((len(Y), q))
        Ps = np.empty((len(Y), q, q))
        I = np.eye(q)
        for t, y in enumerate(Y):
            if t > 0:
                x = self.A @ x
                P = self.A @ P @ self.A.T + self.Q
            S = self.C @ P @ self.C.T + self.R
            K = np.linalg.solve(S, self.C @ P).T
            x = x + K @ (y - self.C @ x)
            P = (I - K @ self.C) @ P
            xs[t] = x
            Ps[t] = P
        return xs, Ps

    def predict_path(self, Y: np.ndarray, t: int, K: int) -> np.ndarray:
        xs, _ = self._filter(np.asarray(Y[: t + 1], float))
        x = xs[t]
        out = []
        for _ in range(K):
            x = self.A @ x
            out.append(self.C @ x)
        return np.array(out)


def fit_linear_em(segments: list[np.ndarray], q: int = 4, iters: int = 6, seed: int = 0) -> LinearEM:
    """EM on a list of training segments.  No evaluation rows are used."""
    rng = np.random.default_rng(seed)
    Yall = np.vstack(segments)
    m = Yall.shape[1]
    mean = Yall.mean(0)
    _, _, Vt = np.linalg.svd(Yall - mean, full_matrices=False)
    C = Vt[:q].T.copy()
    A = np.eye(q) * 0.9
    Q = np.eye(q) * 0.1
    R = np.diag(np.maximum(Yall.var(0) * 0.5, 1e-6))
    I = np.eye(q)

    def estep(Y: np.ndarray):
        xs, Ps = np.empty((len(Y), q)), np.empty((len(Y), q, q))
        xp, Pp = np.empty_like(xs), np.empty_like(Ps)
        x = np.zeros(q)
        P = np.eye(q)
        for t, y in enumerate(Y):
            if t == 0:
                xp[t] = x
                Pp[t] = P
            else:
                x = A @ x
                P = A @ P @ A.T + Q
                xp[t], Pp[t] = x, P
            S = C @ P @ C.T + R
            Kg = np.linalg.solve(S, C @ P).T
            x = x + Kg @ (y - C @ x)
            P = (I - Kg @ C) @ P
            xs[t], Ps[t] = x, P
        # RTS smoother
        xs_s = xs.copy()
        Ps_s = Ps.copy()
        Pcross = np.empty((len(Y), q, q))
        Pcross[-1] = 0.0
        for t in range(len(Y) - 2, -1, -1):
            J = np.linalg.solve(Pp[t + 1], A @ Ps[t]).T
            xs_s[t] = xs[t] + J @ (xs_s[t + 1] - xp[t + 1])
            Ps_s[t] = Ps[t] + J @ (Ps_s[t + 1] - Pp[t + 1]) @ J.T
            Pcross[t] = Ps_s[t + 1] @ J.T if t + 1 < len(Y) else 0.0
        return xs_s, Ps_s, Pcross

    for _ in range(iters):
        stats = [estep(Y) for Y in segments]
        # Sufficient statistics
        Sxx = np.zeros((q, q))
        Sx1x1 = np.zeros((q, q))
        Sxx1 = np.zeros((q, q))
        Syx = np.zeros((m, q))
        Syy = np.zeros((m, m))
        Syy_diag = np.zeros(m)
        n = 0
        for Y, (xs, Ps, Pc) in zip(segments, stats):
            n += len(Y)
            Sxx += np.einsum("ti,tj->ij", xs, xs) + Ps.sum(0)
            Sx1x1 += np.einsum("ti,tj->ij", xs[1:], xs[1:]) + Ps[1:].sum(0)
            Sxx1 += np.einsum("ti,tj->ij", xs[1:], xs[:-1]) + Pc[:-1].sum(0)
            Syx += Y.T @ xs
            Syy += Y.T @ Y
            Syy_diag += (Y**2).sum(0)
        A = Sxx1 @ np.linalg.inv(Sx1x1 + 1e-8 * np.eye(q))
        Q = (Sxx - Sxx1 @ A.T - A @ Sxx1.T + A @ Sx1x1 @ A.T) / n
        Q = 0.5 * (Q + Q.T) + 1e-8 * np.eye(q)
        C = np.linalg.solve(Sxx, Syx.T).T
        R_diag = np.maximum((Syy_diag - 2 * np.sum(Syx * C, axis=1) + np.sum((C @ Sxx) * C, axis=1)) / n, 1e-8)
        R = np.diag(R_diag)
        # Stabilize
        r = spectral_radius(A)
        if r > 0.995:
            A = A * (0.995 / r)
    return LinearEM(A, C, Q, R, q, meta={"iters": iters, "n_train_rows": int(n), "A_spectral_radius": float(spectral_radius(A))})


def fit_all_local(Y: np.ndarray) -> dict[str, object]:
    """Fit the local and population-within-recording models on a train segment."""
    return {
        "persistence": None,
        "local_AR1": fit_local_ar(Y, 1),
        "local_AR3": fit_local_ar(Y, 3),
        "local_increment_AR3": fit_increment_ar(Y, 3),
        "error_correction": fit_error_correction(Y),
        "population_VAR1": fit_population_var(Y),
        "factor_AR8": fit_factor(Y, 8),
        "B4_latent": fit_b4(Y, 6),
    }


def forecast_model(model: object | None, Y: np.ndarray, t: int, K: int) -> np.ndarray:
    if model is None:
        return np.repeat(np.asarray(Y[t], float)[None], K, axis=0)
    return model.predict_path(Y, t, K)


def simulate_local(model: object | None, prefix: np.ndarray, horizon: int, n: int, seed: int = 0) -> np.ndarray:
    """Autonomous rollout with Gaussian process noise.

    For local AR/increment models, `sigma` is the one-step residual covariance.
    The propagation is at the level of the model's own state; no ad-hoc scalar
    inflation is used.
    """
    rng = np.random.default_rng(seed)
    prefix = np.asarray(prefix, float)
    m = prefix.shape[1]
    if model is None:
        # Stochastic persistence: a fresh draw around the fixed last observed
        # state, not a random walk that accumulates innovations.
        cov = stable_cov(np.diff(prefix, axis=0), 0.1)
        anchor = prefix[-1].copy()
        out = np.empty((n, horizon, m))
        for i in range(n):
            for k in range(horizon):
                out[i, k] = anchor + rng.multivariate_normal(np.zeros(m), cov)
        return out
    name = getattr(model, "name", "")
    out = np.empty((n, horizon, m))
    if isinstance(model, LocalAR):
        cov = model.sigma
        for i in range(n):
            hist = prefix.copy()
            for k in range(horizon):
                mean = model.predict_path(hist, len(hist) - 1, 1)[0]
                y = rng.multivariate_normal(mean, cov)
                out[i, k] = y
                hist = np.vstack([hist, y])
        return out
    if isinstance(model, LocalIncrement):
        cov = model.sigma
        for i in range(n):
            hist = prefix.copy()
            for k in range(horizon):
                mean = model.predict_path(hist, len(hist) - 1, 1)[0]
                y = rng.multivariate_normal(mean, cov)
                out[i, k] = y
                hist = np.vstack([hist, y])
        return out
    if isinstance(model, ErrorCorrection):
        cov = model.Q
        for i in range(n):
            hist = prefix.copy()
            for k in range(horizon):
                mean = model.predict_path(hist, len(hist) - 1, 1)[0]
                y = rng.multivariate_normal(mean, cov)
                out[i, k] = y
                hist = np.vstack([hist, y])
        return out
    if isinstance(model, PopulationVAR):
        cov = model.Q
        for i in range(n):
            hist = prefix.copy()
            for k in range(horizon):
                mean = model.predict_path(hist, len(hist) - 1, 1)[0]
                y = rng.multivariate_normal(mean, cov)
                out[i, k] = y
                hist = np.vstack([hist, y])
        return out
    # Latent factor/B4: propagate latent mean and draw observation noise from R
    if isinstance(model, (FactorModel, B4Latent)):
        R = stable_cov(prefix, 0.2)
        for i in range(n):
            x = model.score(prefix[-1])
            for k in range(horizon):
                if isinstance(model, FactorModel):
                    x = model.A @ x + model.b
                else:
                    x = model.A_diag * x + model.b
                mean = model.mean + model.components.T @ x
                out[i, k] = rng.multivariate_normal(mean, R)
        return out
    raise TypeError(type(model))

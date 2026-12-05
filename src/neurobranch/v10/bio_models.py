"""V10 biological baselines and persistence-anchored predictors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neurobranch.v9.bio_models import Persistence, VAR1, FactorState, fit_factor, fit_persistence, fit_var1


@dataclass
class ChannelAR:
    coefs: np.ndarray  # (p, m)
    intercept: np.ndarray
    sigma: np.ndarray
    p: int
    L: int = 8
    name: str = 'T_local_AR'

    def predict(self, Y, U, t, K, L=None):
        hist = np.asarray(Y, float)[:t + 1]
        x = hist[-self.p:][::-1].reshape(-1)
        means, covs = [], []
        for _ in range(K):
            y = self.intercept + self.coefs.T @ x
            means.append(y)
            covs.append(self.sigma)
            x = np.r_[y, x[:-self.coefs.shape[1]]]
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_channel_ar(Y, p=3, ridge=1e-3):
    Y = np.asarray(Y, float); T, m = Y.shape
    X = np.column_stack([Y[p - 1 - j:T - 1 - j] for j in range(p)])
    target = Y[p:]
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ target)
    res = target - X @ coef
    return ChannelAR(coef, target.mean(0) - X.mean(0) @ coef, np.cov(res.T) + 1e-6 * np.eye(m), p)


@dataclass
class IncrementAR:
    coefs: np.ndarray
    intercept: np.ndarray
    sigma_level: np.ndarray
    p: int
    L: int = 8
    name: str = 'R_local_increment'

    def predict(self, Y, U, t, K, L=None):
        Y = np.asarray(Y, float)
        d = np.diff(Y[:t + 1], axis=0)
        x = d[-self.p:][::-1].reshape(-1)
        means, covs = [], []
        level = Y[t].copy()
        for _ in range(K):
            dy = self.intercept + self.coefs.T @ x
            level = level + dy
            means.append(level)
            covs.append(self.sigma_level)
            x = np.r_[dy, x[:-self.coefs.shape[1]]]
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_increment_ar(Y, p=3, ridge=1e-3):
    Y = np.asarray(Y, float); D = np.diff(Y, axis=0); T, m = D.shape
    X = np.column_stack([D[p - 1 - j:T - 1 - j] for j in range(p)])
    target = D[p:]
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ target)
    res = target - X @ coef
    # level forecast covariance from the increment residual; accumulate coherently
    return IncrementAR(coef, target.mean(0) - X.mean(0) @ coef, np.cov(res.T) + 1e-6 * np.eye(m), p)


@dataclass
class ErrorCorrectionVAR:
    A: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    L: int = 8
    name: str = 'T5_error_correction'

    def predict(self, Y, U, t, K, L=None):
        Y = np.asarray(Y, float); level = Y[t].copy(); d = Y[t] - Y[t - 1]
        means, covs = [], []
        for _ in range(K):
            dy = self.A @ np.r_[Y[t], d] + self.b
            level = level + dy
            means.append(level)
            covs.append(self.Q)
            d = dy
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_error_correction(Y, ridge=1e-3):
    Y = np.asarray(Y, float); D = np.diff(Y, axis=0)
    X = np.c_[Y[1:-1], D[:-1], np.ones(len(D) - 1)]
    target = D[1:]
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ target)
    res = target - X @ coef
    m = Y.shape[1]
    return ErrorCorrectionVAR(coef[:2 * m].T, coef[2 * m],
                              np.cov(res.T) + 1e-6 * np.eye(m))


def fit_prefix_local(Y_prefix, kind='ar3'):
    if kind == 'ar1':
        return fit_channel_ar(Y_prefix, 1)
    if kind == 'ar3':
        return fit_channel_ar(Y_prefix, 3)
    if kind == 'inc3':
        return fit_increment_ar(Y_prefix, 3)
    raise ValueError(kind)


def _stack_var_rows(recordings, lags=1):
    Xs, Ys = [], []
    for Y in recordings:
        Y = np.asarray(Y, float)
        for t in range(lags, len(Y)):
            Xs.append(np.r_[Y[t - lags:t][::-1].reshape(-1), 1.0])
            Ys.append(Y[t])
    return np.array(Xs), np.array(Ys)


def fit_population_var(recordings, ridge=1e-2):
    X, Y = _stack_var_rows(recordings, 1)
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ Y)
    res = Y - X @ coef
    m = Y.shape[1]
    return VAR1(coef[:-1].T, coef[-1], np.cov(res.T) + 1e-6 * np.eye(m), name='T4_population_VAR')


def fit_population_error_correction(recordings, ridge=1e-2):
    Xs, Ys = [], []
    for Y in recordings:
        Y = np.asarray(Y, float); D = np.diff(Y, axis=0)
        for t in range(1, len(D)):
            Xs.append(np.r_[Y[t], D[t - 1], 1.0])
            Ys.append(D[t])
    X = np.array(Xs); target = np.array(Ys); m = target.shape[1]
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ target)
    res = target - X @ coef
    return ErrorCorrectionVAR(coef[:2 * m].T, coef[2 * m], np.cov(res.T) + 1e-6 * np.eye(m),
                              name='T5_population_EC')


def fit_population_factor(recordings, q=8):
    mean = np.mean([Y.mean(0) for Y in recordings], axis=0)
    Xall = np.vstack([(np.asarray(Y, float) - mean) for Y in recordings])
    U, s, Vt = np.linalg.svd(Xall, full_matrices=False)
    comps = Vt[:q]
    scores = [(np.asarray(Y, float) - mean) @ comps.T for Y in recordings]
    A, b, Q = None, None, None
    Xs, Ys = [], []
    for S in scores:
        Xs.append(np.c_[S[:-1], np.ones(len(S) - 1)]); Ys.append(S[1:])
    X = np.vstack(Xs); Y = np.vstack(Ys)
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    res = Y - X @ coef
    Q = np.cov(res.T) + 1e-6 * np.eye(q)
    rec = mean + scores[0] @ comps
    R = np.cov((np.asarray(recordings[0], float) - rec).T) + 1e-6 * np.eye(mean.size)
    return FactorState(mean, comps, coef[:-1].T, coef[-1], Q, R, name='T8_population_factor')

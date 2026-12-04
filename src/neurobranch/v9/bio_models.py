"""Simple biological baselines for V9 observational transfer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['Persistence', 'IndependentAR', 'VAR1', 'FactorState']


def _windows(Y, L, K):
    return range(L - 1, len(Y) - K - 1)


@dataclass
class Persistence:
    sigmas: list
    L: int = 8
    name: str = 'BIO0_persistence'

    def predict(self, Y, U, t, K, L=None):
        y = np.asarray(Y, float)[t]
        return {'mean': np.repeat(y[None, :], K, axis=0),
                'cov': np.array([self.sigmas[min(k, len(self.sigmas) - 1)] for k in range(K)])}


def fit_persistence(Y, K=5, L=8):
    Y = np.asarray(Y, float)
    errs = [[] for _ in range(K)]
    for t in _windows(Y, L, K):
        for k in range(K):
            errs[k].append(Y[t] - Y[t + k + 1])
    return Persistence([np.cov(np.array(e).T) + 1e-6 * np.eye(Y.shape[1]) for e in errs], L=L)


@dataclass
class IndependentAR:
    a: np.ndarray
    b: np.ndarray
    sigma: np.ndarray
    L: int = 8
    name: str = 'BIO1_independent_AR'

    def predict(self, Y, U, t, K, L=None):
        x = np.asarray(Y, float)[t].copy()
        means, covs = [], []
        for _ in range(K):
            x = self.a * x + self.b
            means.append(x)
            covs.append(self.sigma)
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_independent_ar(Y, L=8):
    Y = np.asarray(Y, float)
    X = Y[:-1]; T = Y[1:]
    a = np.zeros(Y.shape[1]); b = np.zeros(Y.shape[1]); res = np.zeros_like(T)
    for i in range(Y.shape[1]):
        D = np.c_[X[:, i], np.ones(len(X))]
        coef = np.linalg.lstsq(D, T[:, i], rcond=None)[0]
        a[i], b[i] = coef
        res[:, i] = T[:, i] - D @ coef
    return IndependentAR(a, b, np.cov(res.T) + 1e-6 * np.eye(Y.shape[1]), L=L)


@dataclass
class VAR1:
    A: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    L: int = 8
    name: str = 'BIO2_VAR1'

    def predict(self, Y, U, t, K, L=None):
        x = np.asarray(Y, float)[t].copy()
        P = self.Q.copy()
        means, covs = [], []
        for _ in range(K):
            x = self.A @ x + self.b
            P = self.A @ P @ self.A.T + self.Q
            means.append(x); covs.append(P)
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_var1(Y, L=8, ridge=1e-4):
    Y = np.asarray(Y, float)
    D = np.c_[Y[:-1], np.ones(len(Y) - 1)]
    coef = np.linalg.solve(D.T @ D + ridge * np.eye(D.shape[1]), D.T @ Y[1:])
    res = Y[1:] - D @ coef
    return VAR1(coef[:-1].T, coef[-1], np.cov(res.T) + 1e-6 * np.eye(Y.shape[1]), L=L)


@dataclass
class FactorState:
    mean: np.ndarray
    comps: np.ndarray
    A: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    L: int = 8
    name: str = 'BIO3_factor_state'

    def predict(self, Y, U, t, K, L=None):
        x = (np.asarray(Y, float)[t] - self.mean) @ self.comps.T
        P = self.Q.copy()
        means, covs = [], []
        for _ in range(K):
            x = self.A @ x + self.b
            P = self.A @ P @ self.A.T + self.Q
            means.append(self.mean + x @ self.comps)
            covs.append(self.comps.T @ P @ self.comps + self.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_factor(Y, q=8, L=8):
    Y = np.asarray(Y, float)
    mean = Y.mean(0)
    U, s, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    comps = Vt[:q]
    X = (Y - mean) @ comps.T
    D = np.c_[X[:-1], np.ones(len(X) - 1)]
    coef = np.linalg.lstsq(D, X[1:], rcond=None)[0]
    res = X[1:] - D @ coef
    Q = np.cov(res.T) + 1e-6 * np.eye(q)
    rec = mean + X @ comps
    R = np.cov((Y - rec).T) + 1e-6 * np.eye(Y.shape[1])
    return FactorState(mean, comps, coef[:-1].T, coef[-1], Q, R, L=L)

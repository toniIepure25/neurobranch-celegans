"""V9 estimator ladder J0-J7 and prediction wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neurobranch.v8.baseline import LinearGaussianModel, subspace_identify
from neurobranch.v8.em import em_identify_corrected
from neurobranch.v8.models import fit_m1, fit_m2
from neurobranch.v9.bilinear import BilinearModel
from neurobranch.v9.em import fit_eiv_moment, fit_joint_em, fit_mean_regression

__all__ = ['fit_j0', 'fit_j1', 'fit_j2', 'fit_j3', 'fit_j4', 'fit_j5', 'fit_j6',
           'CalibratedARX', 'DirectARX', 'fit_j7_recursive', 'fit_j7_direct',
           'ScaledCovariance', 'fit_covariance_scale']


def fit_j0(Y, U, r=6, **kw):
    return subspace_identify(Y, U, r)


def fit_j1(Y, U, r=6, init=None, iters=20, **kw):
    if init is None:
        init = subspace_identify(Y, U, r)
    return em_identify_corrected(Y, U, r, init=init, iters=iters)


def fit_j2(Y, U, r=6, base=None, **kw):
    return fit_m2(Y, U, r=r, base=base)


def fit_j3(Y, U, r=6, base=None, **kw):
    base = base or subspace_identify(Y, U, r)
    return fit_mean_regression(base, Y, U)


def fit_j4(Y, U, r=6, base=None, q_kind='full', **kw):
    base = base or subspace_identify(Y, U, r)
    return fit_eiv_moment(base, Y, U, q_kind=q_kind)


def fit_j5(Y, U, r=6, base=None, iters=20, q_kind='full', **kw):
    base = base or subspace_identify(Y, U, r)
    init = BilinearModel(base.A, base.B, [np.zeros((r, r)) for _ in range(U.shape[1])],
                         base.C, base.Q, base.R, L=getattr(base, 'L', 8))
    return fit_joint_em(init, Y, U, iters=iters, q_kind=q_kind, **kw)


def fit_j6(Y, U, r=6, base=None, iters=20, q_kind='diag', q_rank=1, q_shrink=0.2, n_ridge=0.05, **kw):
    return fit_j5(Y, U, r=r, base=base, iters=iters, q_kind=q_kind, q_rank=q_rank,
                  q_shrink=q_shrink, n_ridge=n_ridge, **kw)


@dataclass
class CalibratedARX:
    base: object
    sigmas: list
    L: int = 8
    name: str = 'J7-calibrated-ARX'
    meta: dict = field(default_factory=dict)

    @property
    def m(self): return self.base.sigma.shape[0]

    def predict(self, Y, U, t, K, L=None):
        out = self.base.predict(Y, U, t, K, L)
        covs = [self.sigmas[min(k, len(self.sigmas) - 1)] for k in range(K)]
        return {'mean': out['mean'], 'cov': np.array(covs)}


def _calibration_sigmas(model, Y, U, K, L=8):
    """Per-horizon residual covariance on a held-out calibration segment (recursive predictions)."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    rows = range(L - 1, len(Y) - K - 1)
    errs = [[] for _ in range(K)]
    for t in rows:
        out = model.predict(Y, U, t, K, L)
        for k in range(K):
            errs[k].append(out['mean'][k] - Y[t + k + 1])
    sig = []
    for k in range(K):
        e = np.array(errs[k])
        sig.append(np.cov(e.T) + 1e-6 * np.eye(Y.shape[1]))
    return sig


def fit_j7_recursive(Y, U, K=5, L=8, calib_frac=0.25, ridge=1e-4):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    cut = int(len(Y) * (1 - calib_frac))
    base = fit_m1(Y[:cut], U[:cut], L=L, ridge=ridge)
    sig = _calibration_sigmas(base, Y[cut:], U[cut:], K, L)
    model = CalibratedARX(base, sig, L=L)
    model.meta = {'fit': 'j7_recursive', 'calib_frames': len(Y) - cut}
    return model


@dataclass
class DirectARX:
    L: int
    m: int
    k: int
    K: int
    coefs: list
    mus: list
    sds: list
    sigmas: list
    name: str = 'J7-direct-ARX'
    meta: dict = field(default_factory=dict)

    def _features(self, hist, U, t, h):
        hfeat = hist[::-1].reshape(-1)
        # predetermined open-loop controls from t through t+h-1
        u = np.asarray(U[t:t + h], float).reshape(-1)
        return np.concatenate([hfeat, u, np.ones(1)])

    def predict(self, Y, U, t, K, L=None):
        L = self.L if L is None else L
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        hist = Y[t - L + 1:t + 1].copy()
        means, covs = [], []
        for h in range(1, K + 1):
            f = self._features(hist, U, t, h)
            z = (f[:-1] - self.mus[h - 1]) / self.sds[h - 1]
            z = np.r_[z, 1.0]
            means.append(z @ self.coefs[h - 1])
            covs.append(self.sigmas[h - 1])
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_j7_direct(Y, U, K=5, L=8, calib_frac=0.25, ridge=1e-4):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    cut = int(len(Y) * (1 - calib_frac))
    coefs, mus, sds, sigmas = [], [], [], []
    for h in range(1, K + 1):
        rows = [t for t in range(L - 1, cut - h) if t + h < cut]
        F, T = [], []
        for t in rows:
            hist = Y[t - L + 1:t + 1][::-1].reshape(-1)
            u = U[t:t + h].reshape(-1)
            F.append(np.concatenate([hist, u, np.ones(1)]))
            T.append(Y[t + h])
        F = np.array(F); T = np.array(T)
        mu = F[:, :-1].mean(0); sd = F[:, :-1].std(0); sd[sd < 1e-12] = 1.0
        Z = np.hstack([(F[:, :-1] - mu) / sd, np.ones((len(F), 1))])
        coef = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ T)
        res = T - Z @ coef
        coefs.append(coef); mus.append(mu); sds.append(sd)
        sigmas.append(np.cov(res.T) + 1e-6 * np.eye(Y.shape[1]))
        # calibrate on the held-out tail
    model = DirectARX(L, Y.shape[1], U.shape[1], K, coefs, mus, sds, sigmas)
    model.meta = {'fit': 'j7_direct', 'calib_frames': len(Y) - cut}
    return model


@dataclass
class ScaledCovariance:
    base: object
    alphas: list
    L: int = 8
    name: str = 'J6-calibrated'
    meta: dict = field(default_factory=dict)

    def predict(self, Y, U, t, K, L=None):
        out = self.base.predict(Y, U, t, K, L)
        covs = [float(self.alphas[min(k, len(self.alphas) - 1)]) * np.asarray(c) for k, c in enumerate(out['cov'])]
        return {'mean': out['mean'], 'cov': np.array(covs)}


def fit_covariance_scale(base, Y, U, K=5, L=8, grid=None):
    """Fit one positive predictive-covariance multiplier per horizon on held-out data.

    The mean model is fixed. A multiplier below one sharpens an over-wide predictive law; above one widens an
    over-confident one. This is calibration, not a change of the dynamics, and the multipliers are reported.
    """
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    L = getattr(base, 'L', L)
    rows = range(L - 1, len(Y) - K - 1)
    errs = [[] for _ in range(K)]; covs = [[] for _ in range(K)]
    for t in rows:
        out = base.predict(Y, U, t, K, L)
        for k in range(K):
            errs[k].append(out['mean'][k] - Y[t + k + 1])
            covs[k].append(np.asarray(out['cov'][k]))
    grid = np.linspace(0.25, 3.0, 56) if grid is None else np.asarray(grid, float)
    alphas = []
    for k in range(K):
        E = np.array(errs[k]); S = np.array(covs[k])
        m = E.shape[1]
        best = (np.inf, 1.0)
        for a in grid:
            nll = 0.0
            for e, s in zip(E, S):
                C = a * s + 1e-10 * np.eye(m)
                sign, logdet = np.linalg.slogdet(C)
                nll += 0.5 * (m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(C, e))
            if nll < best[0]:
                best = (nll, float(a))
        alphas.append(best[1])
    model = ScaledCovariance(base, alphas, L=L)
    model.meta = {'fit': 'covariance_scale', 'alphas': alphas}
    return model

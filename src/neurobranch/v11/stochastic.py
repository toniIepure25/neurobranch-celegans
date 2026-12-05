"""V11 parsimonious stochastic forecasting and autonomous rollout."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neurobranch.v9.bio_models import Persistence
from neurobranch.v10.bio_models import fit_channel_ar, fit_error_correction


def shrink_cov(X, lam=0.1):
    X = np.asarray(X, float)
    S = np.cov(X.T)
    m = S.shape[0]
    S = (1 - lam) * S + lam * np.diag(np.diag(S))
    S = 0.5 * (S + S.T)
    ev, V = np.linalg.eigh(S)
    return V @ np.diag(np.maximum(ev, 1e-8)) @ V.T


def corr_cov(X, lam=0.2):
    """Correlated covariance with diagonal shrinkage, preserving cross-neuron terms."""
    X = np.asarray(X, float)
    S = np.cov(X.T)
    m = S.shape[0]
    S = (1 - lam) * S + lam * np.diag(np.diag(S))
    S = 0.5 * (S + S.T)
    ev, V = np.linalg.eigh(S)
    return V @ np.diag(np.maximum(ev, 1e-8)) @ V.T


@dataclass
class RecursiveStochastic:
    base: object
    cov_h: list
    name: str
    L: int = 8
    meta: dict = field(default_factory=dict)

    def predict(self, Y, U, t, K, L=None):
        out = self.base.predict(Y, U, t, K, L)
        covs = [self.cov_h[min(k, len(self.cov_h) - 1)] for k in range(K)]
        return {'mean': out['mean'], 'cov': np.array(covs)}

    def one_step(self, hist):
        hist = np.asarray(hist, float)
        out = self.base.predict(hist, np.zeros((len(hist), 1)), len(hist) - 1, 1, self.L)
        return np.asarray(out['mean'][0]), self.cov_h[0]

    def simulate(self, prefix, horizon, n, seed=0):
        rng = np.random.default_rng(seed)
        hist = [np.asarray(prefix, float).copy() for _ in range(n)]
        samples = np.zeros((n, horizon, hist[0].shape[1]))
        for h in range(horizon):
            for i in range(n):
                mean, cov = self.one_step(hist[i])
                draw = rng.multivariate_normal(mean, cov)
                samples[i, h] = draw
                hist[i] = np.vstack([hist[i], draw])
        return samples


def _horizon_cov(model, Y, K=5, stride=5, lam=0.2):
    Y = np.asarray(Y, float); U = np.zeros((len(Y), 1))
    errs = [[] for _ in range(K)]
    for t in range(8, len(Y) - K - 2, stride):
        out = model.predict(Y, U, t, K, 8)
        for k in range(K):
            errs[k].append(out['mean'][k] - Y[t + k + 1])
    return [corr_cov(np.array(e), lam=lam) for e in errs]


def fit_local(Y, kind='P1', K=5, pop_cov=None, lam=0.5, ridge=1e-3):
    if kind == 'P0':
        cov = shrink_cov(np.diff(Y, axis=0))
        base = Persistence([cov] * K)
        return RecursiveStochastic(base, [cov] * K, 'P0_stochastic_persistence',
                                   meta={'fit': 'difference covariance'})
    if kind == 'P1':
        base = fit_channel_ar(Y, 1, ridge=ridge)
        covs = [np.diag(np.diag(c)) for c in _horizon_cov(base, Y, K)]
        return RecursiveStochastic(base, covs, 'P1_local_AR1_independent')
    if kind == 'P2':
        base = fit_channel_ar(Y, 3, ridge=ridge)
        coefs = np.asarray(base.coefs)
        m = coefs.shape[1]; p = base.p; d = p * m
        C = np.zeros((d, d))
        for j in range(p):
            C[:m, j * m:(j + 1) * m] = coefs[j * m:(j + 1) * m, :].T
        if p > 1:
            C[m:, :-m] = np.eye(d - m)
        rho = float(np.max(np.abs(np.linalg.eigvals(C))))
        if not np.isfinite(coefs).all() or np.max(np.abs(coefs)) > 5.0 or rho > 0.995:
            return fit_local(Y, 'P0', K=K)
        covs = _horizon_cov(base, Y, K)
        if pop_cov is not None:
            covs = [(1 - lam) * c + lam * p for c, p in zip(covs, pop_cov)]
            covs = [corr_cov_from_cov(c) for c in covs]
        return RecursiveStochastic(base, covs, 'P2_local_AR3_shrink')
    raise ValueError(kind)


def corr_cov_from_cov(S, floor=1e-8):
    S = 0.5 * (np.asarray(S, float) + np.asarray(S, float).T)
    ev, V = np.linalg.eigh(S)
    return V @ np.diag(np.maximum(ev, floor)) @ V.T


def fit_population_ec(Ys, K=5, lam=0.2):
    # fit on pooled rows without crossing recording boundaries
    Xs, Ys2 = [], []
    for Y in Ys:
        Y = np.asarray(Y, float); D = np.diff(Y, axis=0)
        for t in range(1, len(D)):
            Xs.append(np.r_[Y[t], D[t - 1], 1.0]); Ys2.append(D[t])
    X = np.array(Xs); target = np.array(Ys2); m = target.shape[1]
    coef = np.linalg.solve(X.T @ X + 1e-2 * np.eye(X.shape[1]), X.T @ target)
    from neurobranch.v10.bio_models import ErrorCorrectionVAR
    A = coef[:2 * m].T; b = coef[2 * m]; res = target - X @ coef
    base = ErrorCorrectionVAR(A, b, corr_cov(res, lam=lam), name='P3_population_EC')
    cov_h = [base.Q.copy() for _ in range(K)]
    return RecursiveStochastic(base, cov_h, 'P3_population_EC_correlated')


def rollout_metrics(samples, observed):
    """samples [n,H,m], observed [H,m]."""
    n, H, m = samples.shape
    mean = samples.mean(0)
    var = samples.var(0, ddof=1)
    obs_var = np.var(observed, axis=0) + 1e-12
    cov = np.array([[np.cov(samples[:, h, j]) for j in range(m)] for h in range(H)])
    # per-horizon 90% empirical interval coverage
    lo = np.percentile(samples, 5, axis=0); hi = np.percentile(samples, 95, axis=0)
    covg = np.mean((observed >= lo) & (observed <= hi))
    # lag-1 autocorrelation, averaged over neurons and ensemble members
    def ac(x):
        x = np.asarray(x)
        return np.mean([np.corrcoef(x[:-1, j], x[1:, j])[0, 1] for j in range(x.shape[1])])
    ac_obs = ac(observed)
    ac_sim = np.mean([ac(samples[i]) for i in range(min(n, 50))])
    # spectral distance
    def psd(x):
        x = x - x.mean(0)
        return np.mean(np.abs(np.fft.rfft(x, axis=0)) ** 2, axis=1)
    p_obs, p_sim = psd(observed), np.mean([psd(samples[i]) for i in range(min(n, 50))], axis=0)
    psd_corr = float(np.corrcoef(np.log1p(p_obs), np.log1p(p_sim))[0, 1]) if len(p_obs) > 2 else float('nan')
    return {'variance_ratio': float(np.mean(var) / np.mean(obs_var)),
            'coverage90': float(covg),
            'ac1_observed': float(ac_obs), 'ac1_simulated': float(ac_sim),
            'ac1_diff': float(abs(ac_obs - ac_sim)),
            'psd_log_corr': psd_corr,
            'mean_mse': float(np.mean((mean - observed) ** 2)),
            'mean_bias': float(np.mean(mean - observed))}

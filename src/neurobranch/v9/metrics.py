"""Predictive metrics shared by the V9 experiments."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

__all__ = ['evaluate', 'energy_score', 'coverage_sharpness', 'autocorrelation_error',
           'intervention_effects', 'intervention_metrics']


def evaluate(model, Y, U, K=5, stride=10, L=None, energy_n=600, seed=0):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    L = getattr(model, 'L', 8) if L is None else L
    t_rows = np.arange(L - 1, len(Y) - K - 1, stride, dtype=int)
    m = Y.shape[1]
    se = np.zeros((len(t_rows), K)); nl = np.zeros((len(t_rows), K)); cov = np.zeros((len(t_rows), K))
    sharp = np.zeros((len(t_rows), K)); es = np.zeros(len(t_rows))
    rng = np.random.default_rng(seed)
    for i, t in enumerate(t_rows):
        out = model.predict(Y, U, t, K, L)
        means = np.asarray(out['mean']); covs = np.asarray(out['cov'])
        for k in range(K):
            e = means[k] - Y[t + k + 1]
            se[i, k] = np.sum(e ** 2)
            S = covs[k] + 1e-10 * np.eye(m)
            sign, logdet = np.linalg.slogdet(S)
            nl[i, k] = 0.5 * (m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e))
            cov[i, k] = float(e @ np.linalg.solve(S, e) <= chi2.ppf(0.9, m))
            sharp[i, k] = float(np.trace(S) / m)
        es[i] = energy_score(means, covs, Y[t + 1:t + K + 1], n=energy_n, rng=rng)
    return {'n_windows': len(t_rows), 'mse': se.mean(0).tolist(), 'nll': nl.mean(0).tolist(),
            'coverage90': cov.mean(0).tolist(), 'sharpness': sharp.mean(0).tolist(),
            'energy_score': float(es.mean()), 'per_window_energy': es.tolist()}


def energy_score(means, covs, target, n=600, rng=None):
    """Energy score for a Gaussian predictive law, approximated by samples.

    The joint across horizons is block-diagonal because only marginal predictive covariances are produced. This is
    labelled a diagonal-joint approximation, not a full trajectory likelihood.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    means = np.asarray(means, float); covs = np.asarray(covs, float); target = np.asarray(target, float).reshape(-1)
    blocks = []
    for S in covs:
        ev, V = np.linalg.eigh(0.5 * (S + S.T) + 1e-10 * np.eye(S.shape[0]))
        blocks.append(V @ np.diag(np.sqrt(np.maximum(ev, 0))) @ V.T)
    X = np.zeros((n, means.size))
    for k, L in enumerate(blocks):
        X[:, k * means.shape[1]:(k + 1) * means.shape[1]] = means[k] + rng.standard_normal((n, means.shape[1])) @ L.T
    d1 = np.linalg.norm(X - target[None, :], axis=1).mean()
    d2 = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2).mean()
    return float(d1 - 0.5 * d2)


def coverage_sharpness(model, Y, U, K=5, stride=10, L=None):
    r = evaluate(model, Y, U, K=K, stride=stride, L=L, energy_n=10)
    return {'coverage90': r['coverage90'], 'sharpness': r['sharpness']}


def autocorrelation_error(Y, Ysim, max_lag=10):
    """Mean absolute autocorrelation difference across channels and lags."""
    A = np.asarray(Y, float); B = np.asarray(Ysim, float)
    errs = []
    for i in range(A.shape[1]):
        a = A[:, i] - A[:, i].mean(); b = B[:, i] - B[:, i].mean()
        for lag in range(1, max_lag + 1):
            ca = np.corrcoef(a[:-lag], a[lag:])[0, 1]
            cb = np.corrcoef(b[:-lag], b[lag:])[0, 1]
            if np.isfinite(ca) and np.isfinite(cb):
                errs.append(abs(ca - cb))
    return float(np.mean(errs)) if errs else float('nan')


def intervention_effects(model, Y, U, rows, K=3, amp=1.0):
    """Predicted response to a one-frame pulse at t relative to a zero-input plan.

    The history up to t is held fixed; only the future planned input differs. This tests the intervention operator,
    not feedback or closed-loop control.
    """
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    out = []
    for t in rows:
        Ub = U.copy(); Ui = U.copy()
        Ub[t:t + K] = 0.0
        Ui[t:t + K] = 0.0
        Ui[t, 0] = amp
        pb = model.predict(Y, Ub, t, K); pi = model.predict(Y, Ui, t, K)
        out.append((np.asarray(pi['mean']) - np.asarray(pb['mean'])))
    return np.array(out)  # (n_windows, K, m)


def intervention_metrics(model, oracle, Y, U, rows, K=3, amp=1.0, effect_floor=0.05):
    me = intervention_effects(model, Y, U, rows, K, amp)
    oe = intervention_effects(oracle, Y, U, rows, K, amp)
    scale = np.max(np.abs(oe), axis=(0, 1), keepdims=True) + 1e-12
    mask = np.abs(oe) > effect_floor * scale
    sign = float(np.mean(np.sign(me[mask]) == np.sign(oe[mask]))) if mask.any() else float('nan')
    num = np.linalg.norm((me - oe).reshape(len(rows), -1), axis=1)
    den = np.linalg.norm(oe.reshape(len(rows), -1), axis=1) + 1e-12
    rel = num / den
    # direction correlation across all window/horizon/channel entries
    a = me.reshape(-1); b = oe.reshape(-1)
    corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else float('nan')
    return {'sign_accuracy': sign, 'relative_error_median': float(np.median(rel)),
            'relative_error_mean': float(np.mean(rel)), 'direction_correlation': corr,
            'effect_rms_oracle': float(np.sqrt(np.mean(oe ** 2))),
            'effect_rms_model': float(np.sqrt(np.mean(me ** 2))), 'n_windows': len(rows)}

"""Branching semantics A/B/C: what each can and cannot represent."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7 import branching as BR
from neurobranch.v7.controlled import KalmanControlled
from neurobranch.v7.systems import make_system


def _sys(fam, seed=0):
    s = make_system(fam, seed)
    return s[0] if isinstance(s, tuple) else s


def _predictor(system, K=4):
    """Wrap a system's exact predictive law in the interface `fan` and `counterfactual_pair` expect."""
    def predict(history, inputs):
        means, covs = [], []
        seq = np.asarray(inputs, dtype=float).reshape(-1)
        for k in range(1, K + 1):
            p = system.predictive(history, k=k, inputs=seq[:k].reshape(-1, 1))
            means.append(p['mean'])
            covs.append(p['cov'])
        return np.array(means), covs
    return predict


def test_fan_matches_predictive_law():
    system = _sys('S2', 0)
    hist = np.zeros(system.L * system.m)
    hist[: system.m] = np.arange(system.m) * 0.3
    predict = _predictor(system, K=3)
    mean, covs = predict(hist, np.ones(3))
    draws = BR.fan(predict, hist, np.ones(3), n=20000, seed=1)
    emp_mean = draws.mean(0)
    emp_cov = np.cov(draws[:, 1, :].T)
    assert np.allclose(emp_mean[1], mean[1], atol=0.05)
    assert np.trace(emp_cov) == pytest.approx(np.trace(covs[1]), rel=0.08)


def test_A_branches_are_independent():
    system = _sys('S2', 0)
    hist = np.zeros(system.L * system.m)
    predict = _predictor(system, K=2)
    a = BR.fan(predict, hist, np.ones(2), n=4000, seed=1)
    b = BR.fan(predict, hist, 0.5 * np.ones(2), n=4000, seed=2)
    assert abs(BR.branch_independence(a, b)) < 0.05


def test_B_cancels_the_noise():
    system = _sys('S2', 0)
    hist = np.zeros(system.L * system.m)
    predict = _predictor(system, K=3)
    diff, mean_diff = BR.counterfactual_pair(predict, hist, np.zeros(3), np.ones(3), n=4000, seed=3)
    # in the linear-Gaussian case every paired difference equals the mean difference exactly
    assert np.allclose(diff, mean_diff[None, :, :], atol=1e-9)
    # independent sampling would not: its difference has variance roughly twice the predictive variance
    a = BR.fan(predict, hist, np.zeros(3), n=4000, seed=4)
    b = BR.fan(predict, hist, np.ones(3), n=4000, seed=5)
    # paired: zero variance across samples; independent: variance of the same order as the predictive variance
    assert np.var(diff, axis=0).max() < 1e-18
    assert np.var(b - a, axis=0).min() > 1e-3


def test_C_differs_from_B_when_the_mechanism_changes():
    system = _sys('S8', 0)
    other = _sys('S8', 1)
    hist = np.zeros(system.L * system.m)
    inputs = np.ones(4)
    diff_c, ya, yb = BR.mechanism_change(system, other, hist, inputs, n=2000, seed=7)
    mean_diff = yb - ya
    assert np.allclose(diff_c.mean(0), mean_diff, atol=0.05)
    # semantics B with the same two input sequences holds the mechanism fixed, so it cannot produce this difference:
    # it returns zero for identical inputs, while the mechanism change returns a non-zero effect
    predict = _predictor(system, K=4)
    diff_b, _ = BR.counterfactual_pair(predict, hist, inputs, inputs, n=8, seed=8)
    assert np.allclose(diff_b, 0.0)
    assert np.linalg.norm(mean_diff) > 0.1


def test_C_needs_a_model_of_the_new_mechanism():
    system = _sys('S8', 0)
    other = _sys('S8', 1)
    hist = np.zeros(system.L * system.m)
    inputs = np.ones(4)
    diff_c, ya, yb = BR.mechanism_change(system, other, hist, inputs, n=200, seed=9)
    rotated = system.with_matrices(B=other.B)
    predict_wrong = _predictor(system, K=4)
    pred = np.array([predict_wrong(hist, inputs)[0][k] for k in range(4)])
    # the unchanged-mechanism model misses the mechanism change by a large margin
    assert np.linalg.norm(pred - yb.mean(0)) > 0.1 * np.linalg.norm(yb.mean(0))


def test_kalman_model_returns_covariances_for_branching():
    system = _sys('S2', 0)
    rng = np.random.default_rng(0)
    T = 400
    Y = np.zeros((T, system.m))
    U = rng.standard_normal((T, 1))
    z = rng.standard_normal(system.d)
    Lq = np.linalg.cholesky(system.Qw + 1e-9 * np.eye(system.d))
    Lr = np.linalg.cholesky(system.R + 1e-9 * np.eye(system.m))
    for t in range(T):
        Y[t] = system.H @ z + Lr @ rng.standard_normal(system.m)
        z = system.F @ z + system.B[:, 0] * U[t, 0] + Lq @ rng.standard_normal(system.d)
    rows = np.arange(system.L, T - 9)
    H = np.stack([Y[t - system.L + 1:t + 1][::-1].reshape(-1) for t in rows])
    K, m = 8, system.m
    YK = np.stack([Y[rows + k] for k in range(1, K + 1)], axis=1).reshape(len(rows), -1)
    model = KalmanControlled().fit(H, U[rows], YK, m=m)
    pred = model.predict(H[0], U[rows[0]:rows[0] + 4])
    assert pred.shape == (K, m)
    assert len(model.last_covs) == K
    assert all(c.shape == (m, m) for c in model.last_covs)

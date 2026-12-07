"""B6 analytic predictive layer: exact conditional Monte Carlo check."""

from __future__ import annotations

import numpy as np

from neurobranch.v7.augmented import ObservationFilterModel


def make_model(seed=0):
    rng = np.random.default_rng(seed)
    n, m = 3, 2
    A = np.diag([0.5, 0.7, 0.8]) + 0.05 * rng.standard_normal((n, n))
    B = rng.normal(size=(n, 1)) * 0.2
    Q = np.eye(n) * 0.05
    D = rng.normal(size=(m, n))
    Gamma = np.diag([0.4, 0.2])
    R = np.eye(m) * 0.05
    return ObservationFilterModel(A, B, Q, D, Gamma, R, n_s=n)


def simulate_conditional(model, Y, U, t, K=5, draws=20000, seed=1):
    rng = np.random.default_rng(seed)
    post = model.filter_window(Y, U, t)
    Lq = np.linalg.cholesky(model.Q + 1e-12 * np.eye(model.n_s))
    Lr = np.linalg.cholesky(model.R + 1e-12 * np.eye(model.m))
    Lp = np.linalg.cholesky(post['cov'] + 1e-12 * np.eye(model.n_s))
    s = post['mean'] + (Lp @ rng.standard_normal((model.n_s, draws))).T
    y = np.tile(Y[t], (draws, 1))
    out = np.zeros((K, draws, model.m))
    for k in range(K):
        s = (model.A @ s.T).T + model.B[:, 0] * U[t + k] + (Lq @ rng.standard_normal((model.n_s, draws))).T
        y = (model.D @ s.T).T + (model.Gamma @ y.T).T + (Lr @ rng.standard_normal((model.m, draws))).T
        out[k] = y
    return out


def test_analytic_mean_and_covariance_match_conditional_monte_carlo():
    model = make_model()
    rng = np.random.default_rng(4)
    T = 120
    U = rng.standard_normal((T, 1))
    # generate a trajectory from the model itself
    s = np.zeros(model.n_s); Y = np.zeros((T, model.m))
    Lq, Lr = np.linalg.cholesky(model.Q), np.linalg.cholesky(model.R)
    for t in range(T):
        prev = Y[t - 1] if t > 0 else np.zeros(model.m)
        Y[t] = model.D @ s + model.Gamma @ prev + Lr @ rng.standard_normal(model.m)
        s = model.A @ s + model.B[:, 0] * U[t, 0] + Lq @ rng.standard_normal(model.n_s)
    t = T - 8
    pred = model.predict(Y, U, t, K=5)
    mc = simulate_conditional(model, Y, U, t, K=5, draws=20000)
    mean_mc = mc.mean(1)
    cov_mc = np.array([np.cov(mc[k].T) for k in range(5)])
    se = mc.std(1) / np.sqrt(mc.shape[1])
    z = np.abs(pred['mean'] - mean_mc) / (se + 1e-12)
    assert z.max() < 5.0, z
    for k in range(5):
        tr = np.trace(pred['cov'][k]) / np.trace(cov_mc[k])
        assert 0.9 < tr < 1.1, tr

"""B5 observation-filter model tests."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.augmented import ObservationFilterModel, fit_observation_filter
from neurobranch.v7.identification import Scaler


def simulate_filtered(T=2400, seed=0):
    rng = np.random.default_rng(seed)
    A = np.diag([0.55, 0.75])
    B = np.array([[0.3], [0.1]])
    D = np.array([[1.0, 0.2], [0.1, 0.8]])
    Gamma = np.diag([0.5, 0.3])
    Q = np.eye(2) * 0.05
    R = np.eye(2) * 0.05
    Lq, Lr = np.linalg.cholesky(Q), np.linalg.cholesky(R)
    U = rng.standard_normal((T, 1))
    s = np.zeros(2); y = np.zeros((T, 2))
    for t in range(T):
        prev = y[t - 1] if t > 0 else np.zeros(2)
        y[t] = D @ s + Gamma @ prev + Lr @ rng.standard_normal(2)
        s = A @ s + B[:, 0] * U[t, 0] + Lq @ rng.standard_normal(2)
    return {'A': A, 'B': B, 'D': D, 'Gamma': Gamma, 'Q': Q, 'R': R}, y, U


def test_fit_learns_a_nonzero_observation_filter_and_stays_finite():
    truth, Y, U = simulate_filtered(seed=1)
    sc = Scaler.fit(Y)
    model = fit_observation_filter(sc.apply(Y), U, n_s=2, iters=18)
    assert isinstance(model, ObservationFilterModel)
    assert np.all(np.isfinite(model.A)) and np.all(np.isfinite(model.Gamma))
    assert np.linalg.norm(model.Gamma) > 0.05
    assert np.max(np.abs(np.linalg.eigvals(model.A))) < 1.0


def test_predict_shapes_covariance_and_psd():
    truth, Y, U = simulate_filtered(T=900, seed=2)
    sc = Scaler.fit(Y)
    model = fit_observation_filter(sc.apply(Y[:600]), U[:600], n_s=2, iters=8)
    Ys = sc.apply(Y)
    out = model.predict(Ys, U, 700, K=5)
    assert out['mean'].shape == (5, 2) and out['cov'].shape == (5, 2, 2)
    for c in out['cov']:
        assert np.allclose(c, c.T)
        assert np.min(np.linalg.eigvalsh(c)) > -1e-8


def test_filter_window_uses_only_the_past_and_current_frame():
    truth, Y, U = simulate_filtered(T=700, seed=3)
    sc = Scaler.fit(Y)
    model = fit_observation_filter(sc.apply(Y[:500]), U[:500], n_s=2, iters=6)
    Ys = sc.apply(Y)
    a = model.filter_window(Ys, U, 600)['mean']
    Y2 = Ys.copy(); U2 = U.copy()
    Y2[601:] += 5.0; U2[601:] *= 3.0
    b = model.filter_window(Y2, U2, 600)['mean']
    assert np.allclose(a, b)


def test_fit_does_not_accept_a_system_argument():
    import inspect
    assert 'system' not in inspect.signature(fit_observation_filter).parameters

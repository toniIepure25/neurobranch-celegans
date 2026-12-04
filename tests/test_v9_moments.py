"""Exactness tests for V9 bilinear filtering/smoothing and posterior moments."""

from __future__ import annotations

import numpy as np

from neurobranch.v8.baseline import _kalman_smoother
from neurobranch.v9.bilinear import (BilinearModel, expected_phi_phi, expected_znext_phi,
                                      expected_residual_cov)


def _linear_model(seed=0):
    rng = np.random.default_rng(seed)
    d, m, k = 4, 3, 1
    A = rng.standard_normal((d, d)) / np.sqrt(d)
    A = A * (0.85 / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-9))
    B = 0.3 * rng.standard_normal((d, k))
    C = rng.standard_normal((m, d)) / np.sqrt(d)
    Q = np.diag(rng.uniform(0.03, 0.08, d))
    R = np.diag(rng.uniform(0.03, 0.08, m))
    return BilinearModel(A, B, [np.zeros((d, d))], C, Q, R), d, m


def test_linear_case_matches_v8_smoother():
    model, d, m = _linear_model()
    rng = np.random.default_rng(2)
    T = 120
    U = rng.uniform(-1, 1, (T, 1))
    Y = rng.standard_normal((T, m))
    v9 = model.smoother(Y, U)
    xs8, Ps8, J8, ll = _kalman_smoother(Y, U, model.A, model.B, model.C, model.Q, model.R, model.m0, model.P0)
    # _kalman_smoother returns smoothed (not filtered) moments.
    for t in range(T):
        assert np.allclose(v9['xs'][t], xs8[t], atol=1e-9)
        assert np.allclose(v9['Ps'][t], Ps8[t], atol=1e-9)
    for t in range(T - 1):
        assert np.allclose(v9['J'][t], J8[t], atol=1e-9)
    assert np.isclose(v9['loglik'], ll, rtol=1e-10, atol=1e-8)


def test_expected_phi_phi_matches_monte_carlo():
    rng = np.random.default_rng(7)
    d, k = 3, 2
    m = rng.standard_normal(d)
    L = rng.standard_normal((d, d)); P = L @ L.T + 0.05 * np.eye(d)
    u = rng.uniform(-1, 1, k)
    E = expected_phi_phi(m, P, u)
    Z = rng.multivariate_normal(m, P, size=200000)
    PHI = np.array([np.concatenate([z, u] + [u[j] * z for j in range(k)]) for z in Z])
    emp = PHI.T @ PHI / len(Z)
    assert np.max(np.abs(E - emp)) < 0.02


def test_expected_znext_phi_and_residual_cov_match_monte_carlo():
    rng = np.random.default_rng(11)
    d, k = 3, 2
    m = np.zeros(d); mn = np.zeros(d)
    L = rng.standard_normal((d, d)); P = L @ L.T + 0.05 * np.eye(d)
    Ln = rng.standard_normal((d, d)); Pn = Ln @ Ln.T + 0.05 * np.eye(d)
    cross = 0.2 * rng.standard_normal((d, d))
    u = rng.uniform(-1, 1, k)
    W = rng.standard_normal((d, d + k + k * d))
    joint = np.block([[P, cross], [cross.T, Pn]])
    joint = joint + 1e-8 * np.eye(2 * d)
    S = rng.multivariate_normal(np.r_[m, mn], joint, size=200000)
    z, zn = S[:, :d], S[:, d:]
    PHI = np.array([np.concatenate([x, u] + [u[j] * x for j in range(k)]) for x in z])
    emp_np = zn.T @ PHI / len(z)
    assert np.max(np.abs(expected_znext_phi(mn, m, cross, u) - emp_np)) < 0.03
    emp_q = (zn - PHI @ W.T).T @ (zn - PHI @ W.T) / len(z)
    ana_q = expected_residual_cov(mn, Pn, m, P, cross, u, W)
    assert np.allclose(ana_q, emp_q, rtol=0.02, atol=0.01)

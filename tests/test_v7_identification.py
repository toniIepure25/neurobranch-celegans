"""Learned state-space identification: correctness on a known system and no-leak contracts."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.identification import (LinearGaussianModel, fit_b4, fit_var1, subspace_identify, em_identify,
                                           true_kf_predict, evaluate_model, Scaler)
from neurobranch.v7.systems import make_system


def known_system(T=2200, seed=0):
    rng = np.random.default_rng(seed)
    d, m = 4, 3
    A = np.diag([0.45, 0.62, 0.76, 0.86])
    B = rng.normal(size=(d, 1)) * 0.4
    C = rng.normal(size=(m, d))
    Q = np.eye(d) * 0.08
    R = np.eye(m) * 0.08
    U = rng.standard_normal((T, 1))
    Lq, Lr = np.linalg.cholesky(Q), np.linalg.cholesky(R)
    x = np.zeros(d); Y = np.zeros((T, m))
    for t in range(T):
        Y[t] = C @ x + Lr @ rng.standard_normal(m)
        x = A @ x + B[:, 0] * U[t, 0] + Lq @ rng.standard_normal(d)
    return {'A': A, 'B': B, 'C': C, 'Q': Q, 'R': R}, Y, U


def test_subspace_returns_stable_finite_model():
    _, Y, U = known_system()
    sc = Scaler.fit(Y)
    model = subspace_identify(sc.apply(Y), U, 4)
    assert model.d == 4 and np.all(np.isfinite(model.A))
    assert np.max(np.abs(np.linalg.eigvals(model.A))) < 1.0


def test_em_matches_true_kf_on_a_known_system():
    sysd, Y, U = known_system(T=2600, seed=1)
    sc = Scaler.fit(Y)
    model = em_identify(sc.apply(Y), U, 4, iters=20, seed=4)
    # fresh trajectory
    rng = np.random.default_rng(7)
    T = 700
    Ut = rng.standard_normal((T, 1))
    Lq, Lr = np.linalg.cholesky(sysd['Q']), np.linalg.cholesky(sysd['R'])
    x = np.zeros(4); Yt = np.zeros((T, 3))
    for t in range(T):
        Yt[t] = sysd['C'] @ x + Lr @ rng.standard_normal(3)
        x = sysd['A'] @ x + sysd['B'][:, 0] * Ut[t, 0] + Lq @ rng.standard_normal(4)

    class Obj:
        pass
    obj = Obj()
    obj.F, obj.B, obj.H, obj.Qw, obj.R, obj.d = sysd['A'], sysd['B'], sysd['C'], sysd['Q'], sysd['R'], 4

    eb = evaluate_model(model, sc.apply(Yt), Ut, K=5, stride=10)
    eo = evaluate_model(_Oracle(obj), sc.apply(Yt), Ut, K=5, stride=10)
    ratio = np.array(eb['mse']) / np.array(eo['mse'])
    assert ratio[0] < 1.25, ratio
    assert ratio.max() < 1.6, ratio


class _Oracle:
    """Adapter exposing true_kf_predict through the evaluate_model protocol."""

    def __init__(self, obj):
        self.obj = obj
        self.L = 8

    def predict(self, Y, U, t, K, L=8):
        return true_kf_predict(self.obj, Y, U, t, K, L)


def test_var_baseline_is_finite_and_fit_b4_selects_a_dimension():
    _, Y, U = known_system(T=1800, seed=2)
    sc = Scaler.fit(Y)
    Ys = sc.apply(Y)
    var = fit_var1(Ys, U)
    assert np.all(np.isfinite(var.A))
    T = 400
    rng = np.random.default_rng(3)
    Uv = rng.standard_normal((T, 1))
    res = fit_b4(Ys[:1400], U[:1400], Ys[1400:], U[1400:], r_grid=(2, 4), restarts=0, iters=8)
    assert res['model'].d in (2, 4)
    assert res['selected']['r'] in (2, 4)


def test_model_does_not_accept_a_system_argument():
    """Contract check: the deployable fitter takes arrays only, never the generating object."""
    import inspect
    sig = inspect.signature(fit_b4)
    assert 'system' not in sig.parameters

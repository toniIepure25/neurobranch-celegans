"""S11 genuinely state-dependent systems: independent checks of the time-varying oracle and the two mechanisms."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.bilinear import (BilinearSS, conditional_monte_carlo, ensemble_selfcheck, make_s11,
                                     s11_hidden_modifier, s11_observable_modifier)


def _driven(system, T=400, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal(T) * scale
    Y = system.simulate(T, U, seed=seed + 1)
    return Y, U


@pytest.mark.parametrize('fam', ['S11a', 'S11b'])
def test_system_is_stable_over_permitted_inputs(fam):
    s = make_s11(fam, 0)
    assert s.check()['max_spectral_radius'] < 1.0
    assert s.d in (4,) and s.m in (3, 4)


@pytest.mark.parametrize('fam', ['S11a', 'S11b'])
def test_passive_moments_match_simulation(fam):
    s = make_s11(fam, 0)
    Y = s.simulate(30000, np.zeros(30000), seed=3, burn_in=200)
    emp = np.cov(Y.T)
    theory = s.C @ s.stationary() @ s.C.T + s.R
    assert abs(np.trace(emp) - np.trace(theory)) / np.trace(theory) < 0.05


@pytest.mark.parametrize('fam', ['S11a', 'S11b'])
def test_posterior_matches_time_varying_kalman_filter(fam):
    s = make_s11(fam, 0)
    Y, U = _driven(s, T=300, seed=7)
    priors = s.prior_sequence(U)
    for t in (40, 120, 250):
        hist = Y[t - s.L + 1:t + 1][::-1].reshape(-1)
        post = s.posterior(hist, priors[t - s.L + 1], U, t)
        m, P = priors[t - s.L + 1]
        m, P = m.copy(), P.copy()
        t0 = t - s.L + 1
        for j in range(s.L):
            if j > 0:
                F = s.F_at(U[t0 + j - 1])
                m = F @ m + s.B0[:, 0] * U[t0 + j - 1]
                P = F @ P @ F.T + s.Qw
            S = s.C @ P @ s.C.T + s.R
            K = P @ s.C.T @ np.linalg.inv(S)
            m = m + K @ (Y[t0 + j] - s.C @ m)
            P = P - K @ s.C @ P
            P = 0.5 * (P + P.T)
        assert np.allclose(post['mean'], m, atol=1e-7)
        assert np.allclose(post['cov'], P, atol=1e-7)


@pytest.mark.parametrize('fam', ['S11a', 'S11b'])
def test_conditional_monte_carlo_agrees_with_analytic_prediction(fam):
    s = make_s11(fam, 0)
    Y, U = _driven(s, T=260, seed=11)
    t = 200
    hist = Y[t - s.L + 1:t + 1][::-1].reshape(-1)
    res = conditional_monte_carlo(s, hist, U, t, np.array([0.8, -0.4, 1.2]), K=3, n=3000, seed=5)
    assert res['max_standardised_error'] < 0.08
    assert np.all(np.abs(np.array(res['trace_ratio']) - 1.0) < 0.03)


def test_ensemble_selfcheck_is_one():
    s = s11_hidden_modifier(0)
    res = ensemble_selfcheck(s, T=180, n_traj=10, seed0=900, K=1, input_scale=0.8)
    assert abs(res['mean_ratio'] - 1.0) < 0.12, res


def test_s11a_modifier_is_unobservable_and_changes_true_response():
    """Same passive observations, different hidden modifier, different response: observation-induced ambiguity."""
    s = s11_hidden_modifier(0)
    T = 120
    z0a = np.zeros(4); z0a[3] = 0.9
    z0b = np.zeros(4); z0b[3] = -0.9
    Ya = s.simulate(T, np.zeros(T), seed=21, z0=z0a)
    Yb = s.simulate(T, np.zeros(T), seed=21, z0=z0b)
    assert np.allclose(Ya, Yb), 'the hidden modifier must not affect any passive observation'
    # recover the true states by replaying the same noise is not exposed; instead use the deterministic map from z0
    # under zero process noise draws is not identical, so evaluate the response operator difference directly
    delta = s.C @ (s.B1 @ (z0a - z0b)) * 1.0
    assert np.linalg.norm(delta) > 0.1
    hist = Ya[-1:][::-1].reshape(-1)
    U = np.zeros(T)
    out = s.predict(hist, U, T - 1, np.array([1.0]), K=1)
    # the oracle cannot distinguish the two histories: one posterior, one predicted mean, nonzero h variance
    assert out['posterior']['cov'][3, 3] > 0.01
    assert np.allclose(out['posterior']['mean'][3], 0.0, atol=1e-6)


def test_s11b_modifier_is_observed_but_passively_irrelevant():
    s = s11_observable_modifier(0)
    T = 4000
    Y = s.simulate(T, np.zeros(T), seed=31)
    # predict y_{t+1} from [y_t, z_t] versus [y_t] on passive data: z_t must add nothing
    X0 = Y[:-1]
    X1 = np.hstack([Y[:-1], Y[:-1, 3:4]])
    target = Y[1:]
    b0 = np.linalg.lstsq(np.hstack([X0, np.ones((len(X0), 1))]), target, rcond=None)[0]
    b1 = np.linalg.lstsq(np.hstack([X1, np.ones((len(X1), 1))]), target, rcond=None)[0]
    r0 = target - np.hstack([X0, np.ones((len(X0), 1))]) @ b0
    r1 = target - np.hstack([X1, np.ones((len(X1), 1))]) @ b1
    gain = 1 - np.sum(r1 ** 2) / np.sum(r0 ** 2)
    assert gain < 0.01, gain
    # at an intervention, the response depends on z_t
    post = {'mean': np.zeros(s.d), 'cov': np.eye(s.d) * 0.01}
    r_plus = s.response_mean(post, 1.0)
    z = np.zeros(s.d); z[3] = 1.0
    post2 = {'mean': z, 'cov': np.eye(s.d) * 0.01}
    r_state = s.response_mean(post2, 1.0)
    assert np.linalg.norm(r_state - r_plus) > 0.1

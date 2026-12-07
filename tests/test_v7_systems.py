"""V7 synthetic systems: analytic oracles against independent simulation and estimation.

Three kinds of check, none of which reuses the analytic code path:

1. stationarity: sample moments against the Lyapunov solution;
2. conditioning: the closed-form posterior and predictive laws against a hand-written Kalman filter and against
   least-squares estimates of the same conditional means;
3. interventions: the analytic input response against the mean of many simulated responses.

Also checks that the observational-equivalence pairs really are observationally equivalent (identical spontaneous law)
while their input responses differ.
"""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.systems import FAMILIES, LinearSS, make_system


def pair(fam):
    s = make_system(fam, 0)
    return s if isinstance(s, tuple) else (s,)


@pytest.mark.parametrize('fam', sorted(FAMILIES))
def test_stationary_covariance_matches_simulation(fam):
    for s in pair(fam):
        s.L = 4
        Y = s.simulate(40000, seed=1, burn_in=200)
        emp = np.cov(Y.T)
        theory = s.H @ s.stationary() @ s.H.T + s.R
        rel = abs(np.trace(emp) - np.trace(theory)) / np.trace(theory)
        assert rel < 0.06, (fam, rel)


@pytest.mark.parametrize('fam', sorted(FAMILIES))
def test_posterior_matches_kalman_filter(fam):
    for s in pair(fam):
        s.L = 6
        Y = s.simulate(800, seed=2, burn_in=100)
        # hand-written filter over exactly the L observed frames the closed form conditions on, with the stationary
        # prior at the first of them: conditioning on a finite window is what `posterior` computes
        Y = Y[-s.L:]
        x = np.zeros(s.d); P = s.stationary().copy()
        for t in range(len(Y)):
            if t > 0:
                x = s.F @ x; P = s.F @ P @ s.F.T + s.Qw
            Sv = s.H @ P @ s.H.T + s.R
            K = P @ s.H.T @ np.linalg.inv(Sv)
            x = x + K @ (Y[t] - s.H @ x)
            P = P - K @ s.H @ P
            P = 0.5 * (P + P.T)
        hist = Y[-s.L:][::-1].reshape(-1)
        post = s.posterior(hist)
        assert np.allclose(post['mean'], x, atol=1e-6), fam
        assert np.allclose(post['cov'], P, atol=1e-6), fam


@pytest.mark.parametrize('fam', ['S1', 'S2', 'S5', 'S8'])
def test_predictive_mean_matches_least_squares(fam):
    for s in pair(fam):
        s.L = 4
        Y = s.simulate(60000, seed=3, burn_in=100)
        X = np.stack([Y[t - s.L + 1:t + 1][::-1].reshape(-1) for t in range(s.L, len(Y) - 1)])
        tgt = Y[s.L + 1:]
        beta = np.linalg.lstsq(X, tgt, rcond=None)[0]
        hc = s.history_covariance()
        analytic = s.H @ s.F @ hc['Szh'] @ np.linalg.inv(hc['Shh'])
        assert np.allclose(beta.T, analytic, atol=2e-2), (fam, np.max(np.abs(beta.T - analytic)))


def test_input_response_matches_simulation_mean():
    s = make_system('S2', 0)
    s.L = 4
    k, n_rep = 4, 3000
    u = np.zeros((k, 1)); u[0, 0] = 1.0
    hist = s.simulate(20, seed=4, burn_in=50)[-s.L:][::-1].reshape(-1)
    post = s.posterior(hist)
    rng = np.random.default_rng(5)
    Lq = np.linalg.cholesky(s.Qw)
    outs = []
    for _ in range(n_rep):
        z = post['mean'] + np.linalg.cholesky(post['cov'] + 1e-12 * np.eye(s.d)) @ rng.standard_normal(s.d)
        traj = []
        for t in range(k):
            z = s.F @ z + s.B @ u[t] + Lq @ rng.standard_normal(s.d)
            traj.append(s.H @ z)
        outs.append(traj)
    emp = np.mean(outs, axis=0)
    analytic = np.stack([s.predictive(hist, k=t + 1, inputs=u[:t + 1])['mean'] for t in range(k)])
    assert np.allclose(emp, analytic, atol=0.03), (emp, analytic)


def test_impulse_response_matches_average_simulated_response():
    s = make_system('S3', 0)
    k, n_rep = 5, 2000
    u = np.zeros((k, 1)); u[0, 0] = 1.0
    rng = np.random.default_rng(6)
    Lq = np.linalg.cholesky(s.Qw)
    acc = np.zeros((k, s.m))
    for _ in range(n_rep):
        z = np.zeros(s.d)
        for t in range(k):
            z = s.F @ z + s.B @ u[t] + Lq @ rng.standard_normal(s.d)
            acc[t] += s.H @ z
    emp = acc / n_rep
    theory = s.impulse_response(k)[:, :, 0]
    assert np.allclose(emp, theory, atol=0.05), (fam_note := 'S3', emp - theory)


@pytest.mark.parametrize('fam', ['S6', 'S8'])
def test_equivalence_pairs_share_the_spontaneous_law_and_differ_in_response(fam):
    a, b = make_system(fam, 0)
    a.L = b.L = 5
    assert np.allclose(a.F, b.F) and np.allclose(a.H, b.H)
    assert np.allclose(a.Qw, b.Qw) and np.allclose(a.R, b.R)
    assert np.allclose(a.history_covariance()['Shh'], b.history_covariance()['Shh'], atol=1e-12)
    ira, irb = a.impulse_response(6), b.impulse_response(6)
    assert np.linalg.norm(ira - irb) > 0.1
    # a strong input on each system moves a different observed unit
    assert not np.allclose(ira[0], irb[0])


def test_unstable_system_is_refused():
    s = make_system('S1', 0).with_matrices(F=np.eye(4) * 1.2)
    with pytest.raises(ValueError):
        s.check()


def test_history_length_is_enforced():
    s = make_system('S2', 0)
    with pytest.raises(ValueError):
        s.posterior(np.zeros(3))

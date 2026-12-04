"""V7 information-loss decomposition: identities, signs, leaks, and a Monte Carlo check."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.loss import (Representation, attribution_counterexample, kl_gaussian, log_decomposition,
                                 mutual_information, squared_decomposition, tv_upper_bound)
from neurobranch.v7.systems import make_system


def _system(fam='S2', seed=0, L=6):
    s = make_system(fam, seed)
    s.L = L
    return s


def _pca(system, q, name=None):
    hc = system.history_covariance()
    ev, V = np.linalg.eigh(hc['Shh'])
    return Representation(V[:, ::-1][:, :q].T, name or f'pca{q}')


def test_decomposition_adds_up():
    for fam in ['S1', 'S2', 'S5', 'S8']:
        for s in (make_system(fam, 0) if isinstance(make_system(fam, 0), tuple) else (make_system(fam, 0),)):
            s.L = 5
            for q in [1, 2, s.L * s.m]:
                rep = _pca(s, q)
                d = squared_decomposition(s, rep)
                assert abs(d['sum_check_residual']) < 1e-9, (fam, q)
                assert d['L_obs'] > -1e-9 and d['L_rep'] > -1e-9, (fam, q, d)


def test_full_history_has_no_representation_loss():
    s = _system('S2', L=6)
    rep = Representation(np.eye(s.L * s.m), 'full')
    d = squared_decomposition(s, rep)
    assert abs(d['L_rep']) < 1e-9
    assert d['L_obs'] > 0


def test_dimension_is_monotone_in_risk_for_nested_representations():
    s = _system('S2', L=6)
    risks = [squared_decomposition(s, _pca(s, q))['R_Z'] for q in (1, 2, 4, 8, 12)]
    assert all(b <= a + 1e-9 for a, b in zip(risks, risks[1:])), risks


def test_observation_loss_matches_residual_variance_by_monte_carlo():
    s = _system('S2', L=4)
    Y = s.simulate(40000, seed=1, burn_in=200)
    rows = np.stack([Y[t - s.L + 1:t + 1][::-1].reshape(-1) for t in range(s.L, len(Y) - 1)])
    tgt = Y[s.L + 1:]
    beta = np.linalg.lstsq(rows, tgt, rcond=None)[0]
    resid = tgt - rows @ beta
    emp = float(np.mean(np.sum(resid ** 2, axis=1)))
    ana = squared_decomposition(s, Representation(np.eye(s.L * s.m), 'full'))['R_H']
    assert abs(emp - ana) / ana < 0.03, (emp, ana)


def test_log_decomposition_adds_up_and_information_is_ordered():
    s = _system('S2', L=6)
    for q in (1, 3, 6):
        rep = _pca(s, q)
        d = log_decomposition(s, rep)
        assert abs(d['sum_check_residual']) < 1e-9
        assert d['observation_gap'] > -1e-9
        assert d['representation_gap'] > -1e-9
        assert d['I_yS'] >= d['I_yH'] >= d['I_yZ'] - 1e-9


def test_leak_produces_a_negative_representation_loss():
    out = attribution_counterexample()
    assert out['cases']['strong_leak']['L_rep'] < 0


def test_kl_is_zero_at_equality_and_matches_monte_carlo():
    rng = np.random.default_rng(0)
    d = 3
    p_mu, q_mu = np.zeros(d), np.ones(d) * 0.5
    p_cov = np.eye(d)
    q_cov = np.diag([1.4, 0.7, 1.1])
    x = rng.multivariate_normal(p_mu, p_cov, size=200000)
    # density ratio in closed form
    q_inv = np.linalg.inv(q_cov)
    _, ldp = np.linalg.slogdet(p_cov)
    _, ldq = np.linalg.slogdet(q_cov)
    logp = -0.5 * (np.einsum('ij,jk,ik->i', x - p_mu, np.linalg.inv(p_cov), x - p_mu) + ldp + d * np.log(2 * np.pi))
    logq = -0.5 * (np.einsum('ij,jk,ik->i', x - q_mu, q_inv, x - q_mu) + ldq + d * np.log(2 * np.pi))
    emp = float(np.mean(logp - logq))
    ana = kl_gaussian(p_mu, p_cov, q_mu, q_cov)
    assert abs(emp - ana) < 0.02, (emp, ana)
    assert kl_gaussian(p_mu, p_cov, p_mu, p_cov) < 1e-9


def test_tv_bound_holds_against_a_crude_estimate():
    x = np.random.default_rng(1).standard_normal((400000, 1))
    p = (0.0, np.eye(1) * 1.0)
    q = (0.0, np.eye(1) * 1.4)
    # crude TV estimate via histograms in one dimension
    grid = np.linspace(-6, 6, 400)
    dens_p = np.exp(-0.5 * grid ** 2 / p[1][0, 0]) / np.sqrt(2 * np.pi * p[1][0, 0])
    dens_q = np.exp(-0.5 * grid ** 2 / q[1][0, 0]) / np.sqrt(2 * np.pi * q[1][0, 0])
    tv_est = 0.5 * np.trapezoid(np.abs(dens_p - dens_q), grid)
    bound = tv_upper_bound(p[1][0:1, 0:1] * 0 + np.zeros(1), np.eye(1), np.zeros(1), np.eye(1) * 1.4)
    assert bound['pinsker'] >= tv_est - 0.02

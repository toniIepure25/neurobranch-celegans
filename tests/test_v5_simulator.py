"""Tests for the V5 world model: the properties a simulator must have before any experiment may use it."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v5.simulator import WorldModel, WorldModelConfig, spectral_radius, stationary_cov


def make(**kw):
    cfg = WorldModelConfig(n_units=6, lag=2, seed=3, **kw)
    return WorldModel(cfg)


def test_stability_is_enforced_and_reported():
    m = make(shared_state_dim=3)
    assert m.rho < 1.0
    assert m.diagnose()['stable'] is True


def test_unstable_config_is_projected_back_into_the_stable_region():
    m = make()
    m.D[0] = np.eye(6) * 1.5            # deliberately unstable
    m._build_companion()
    assert m.rho < 1.0


def test_stationary_covariance_solves_the_lyapunov_equation():
    m = make(shared_state_dim=2)
    S = stationary_cov(m.F, m.Qa)
    resid = S - (m.F @ S @ m.F.T + m.Qa)
    assert np.linalg.norm(resid) / np.linalg.norm(S) < 1e-8


def test_sampled_covariance_matches_the_analytic_stationary_covariance():
    m = make()
    stats = m.rollout_stats(T=1200, n=8, seed=1)
    assert stats['c0_rel_err'] < 0.12
    assert stats['c1_rel_err'] < 0.15


def test_forecast_depends_only_on_the_last_lag_frames():
    m = make(shared_state_dim=2)
    hist = m.sample(60, mask=None)['y']
    a = m.forecast(hist, h=4, n_samples=1, seed=7)
    b = m.forecast(hist[-m.cfg.lag:], h=4, n_samples=1, seed=7)
    assert np.allclose(a, b)
    # and it is not a constant: different history, different forecast
    c = m.forecast(hist[-m.cfg.lag:] + 0.5, h=4, n_samples=1, seed=7)
    assert not np.allclose(a, c)


def test_branching_shares_the_prefix_and_diverges():
    m = make()
    prefix = m.sample(30)['y']
    br = m.branch(prefix, horizon=10, n_branches=5, seed=2)
    assert br['branches'].shape == (5, 10, 6)
    assert np.allclose(br['prefix'], prefix)
    assert np.std(br['branches'][:, 0], axis=0).max() > 0


def test_modules_switch_structure_not_just_parameters():
    a = make()
    b = make(shared_state_dim=4)
    assert a.dim != b.dim
    assert a.cfg.describe()['modules']['shared_state']['dim'] == 0
    assert b.cfg.describe()['modules']['shared_state']['dim'] == 4


def test_masks_and_calcium_space_labelling():
    m = make()
    mask = np.zeros((40, 6))
    mask[:, :3] = 1.0
    s = m.sample(40, mask=mask)
    assert np.allclose(s['y'][:, 3:], 0)
    assert s['space'] == 'calcium'
    assert 'calcium' in m.provenance()['config']['space_note']


def test_set_module_rebuilds_and_preserves_stability():
    m = make()
    m.set_module(shared_state_dim=3, pop_residual_rank=2)
    assert m.dim == 2 * 6 + 3
    assert m.rho < 1.0


def test_spectral_radius_of_a_known_matrix():
    assert spectral_radius(np.diag([0.5, -0.9])) == pytest.approx(0.9)

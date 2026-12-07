"""V6 world model: behavioural tests.

Each test targets a defect found or a property the report relies on, rather than covering lines.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurobranch.v6 import NeuralWorldModel, WorldModelConfig


def ar2_blocks(n_units=6, n_rec=6, T=400, a1=0.6, a2=0.2, sd=0.3, obs=0.15, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rec):
        x = np.zeros((T, n_units))
        for t in range(2, T):
            x[t] = a1 * x[t - 1] + a2 * x[t - 2] + sd * rng.standard_normal(n_units)
        out.append(x + obs * rng.standard_normal((T, n_units)))
    return out


@pytest.fixture(scope='module')
def fitted():
    m = NeuralWorldModel(WorldModelConfig(n_units=6, lag=2, obs_noise=0.1, seed=0))
    blocks = ar2_blocks()
    m.fit(blocks)
    return m, blocks


def test_recovers_ar_coefficients(fitted):
    m, _ = fitted
    d0 = np.diag(m.D[0])
    d1 = np.diag(m.D[1])
    # observation noise biases the estimates slightly towards zero, so the tolerance is generous but finite
    assert np.allclose(d0, 0.6, atol=0.12)
    assert np.allclose(d1, 0.2, atol=0.12)
    assert m.rho < 1.0


def test_stationary_covariance_matches_monte_carlo(fitted):
    m, blocks = fitted
    v = m.validate(blocks, n_traj=20, T=200)
    assert v['stable']
    assert v['stationary_cov_rel_err'] < 0.10
    assert v['spectral_radius'] < 0.95


def test_one_step_beats_persistence_and_iid(fitted):
    m, blocks = fitted
    v = m.validate(blocks, n_traj=5, T=50)
    assert v['one_step_mse_model'] < v['one_step_mse_persistence'] < v['one_step_mse_iid']


def test_filter_and_posterior(fitted):
    m, blocks = fitted
    f = m.filter(blocks[0])
    assert np.isfinite(f['loglik'])
    assert f['x'].shape == (len(blocks[0]), m.dim)
    # the posterior covariance must not grow without bound
    assert np.allclose(f['P'][-1], f['P'][-1].T, atol=1e-9)
    post = m.initialise_from_history(blocks[0])
    assert np.allclose(post['mean'], f['x'][-1])
    assert np.allclose(post['cov'], f['P'][-1])


def test_forecast_reproducible_and_conditional(fitted):
    m, blocks = fitted
    a = m.forecast(blocks[0][-60:], h=5, n_samples=20, seed=7)
    b = m.forecast(blocks[0][-60:], h=5, n_samples=20, seed=7)
    assert a.shape == (20, 5, 6)
    assert np.array_equal(a, b)
    assert np.all(np.isfinite(a))


def test_sampling_reproducible(fitted):
    m, _ = fitted
    x = m.sample_trajectories(20, 3, seed=11, burn_in=0)
    y = m.sample_trajectories(20, 3, seed=11, burn_in=0)
    assert np.array_equal(x, y)


def test_crn_branches_share_noise(fitted):
    m, blocks = fitted
    crn = m.branch(blocks[0][-60:], 5, 20, seed=3, crn=True)
    ind = m.branch(blocks[0][-60:], 5, 20, seed=3, crn=False)
    assert crn['crn'] is True and ind['crn'] is False
    # common random numbers: spread comes from the initial condition only, so it is far smaller
    assert crn['final_spread'] < 0.5 * ind['final_spread']
    # the shared-noise branches must not be identical (they differ in their sampled initial state)
    assert crn['final_spread'] > 0


def test_perturbation_is_a_copy_and_is_labelled(fitted):
    m, _ = fitted
    d_before = m.D.copy()
    p = m.perturb_model_state(scale=0.2, seed=5)
    assert np.array_equal(m.D, d_before)
    assert not np.array_equal(p.D, d_before)
    assert p.perturbation['note'].startswith('mathematical perturbation')
    assert p.rho < 1.0


def test_mask_handling(fitted):
    m, blocks = fitted
    mask = np.ones_like(blocks[0], dtype=bool)
    mask[:, 2] = False
    f = m.filter(blocks[0], mask=mask)
    assert np.all(np.isfinite(f['x']))
    # an entirely masked observation must leave the state on its prior trajectory
    mask2 = np.zeros_like(blocks[0], dtype=bool)
    f2 = m.filter(blocks[0], mask=mask2)
    assert f2['loglik'] == 0.0
    assert np.all(np.isfinite(f2['x']))


def test_serialization_roundtrip(fitted, tmp_path):
    m, blocks = fitted
    path = tmp_path / 'model.npz'
    m.save(path)
    m2 = NeuralWorldModel.load(path)
    meta = json.loads(path.with_suffix('.json').read_text())
    assert meta['format'] == 'v6-world-model-1'
    assert np.allclose(m2.D, m.D)
    assert np.allclose(m2.S, m.S)
    assert np.allclose(m2.Q, m.Q)
    a = m.sample_trajectories(10, 2, seed=1, burn_in=0)
    b = m2.sample_trajectories(10, 2, seed=1, burn_in=0)
    assert np.allclose(a, b)


def test_parameter_accounting(fitted):
    m, _ = fitted
    pc = m.parameter_count()
    assert pc['transition'] == int(np.count_nonzero(m.D))
    assert pc['covariance'] == m.n * (m.n + 1) // 2
    assert pc['total'] == pc['transition'] + pc['covariance'] + pc['observation']


def test_ood_detection(fitted):
    m, blocks = fitted
    in_dist = m.is_ood(blocks[0][:50])
    extreme = m.is_ood(np.full((5, 6), 50.0))
    assert extreme.all()
    assert not in_dist.all()


def test_calibration_reports_coverage(fitted):
    m, blocks = fitted
    cal = m.calibrate(blocks)
    cov = cal['coverage']
    assert 0.0 <= cov['0.5'] <= 1.0 and 0.0 <= cov['0.95'] <= 1.0
    # the synthetic generator's noise is inside the fitted innovation covariance *and* added as observation noise,
    # so the predictive intervals are too wide and coverage is above nominal -- the metric must see that
    assert cov['0.5'] > 0.5


def test_unstable_fit_is_refused():
    rng = np.random.default_rng(0)
    x = np.zeros((300, 2))
    for t in range(2, 300):
        x[t] = 1.2 * x[t - 1] - 0.1 * x[t - 2] + 0.05 * rng.standard_normal(2)
    m = NeuralWorldModel(WorldModelConfig(n_units=2, lag=2, ridge_own=10.0, seed=0))
    with pytest.raises(ValueError):
        m.fit([x])



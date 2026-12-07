"""V7 preflight 1.4: independent verification of the frozen V6 simulator.

Every test here re-derives the quantity from the model's declared parameters with code written independently of
`world_model.py`. The point is not coverage but disagreement: if the implementation and the independent calculation agree
on the transition, the filter, the stationary law, the forecast covariance, the calibration, the random-number behaviour,
the branch schemes, serialisation and missing data, then the V6 numbers rest on a checked artefact.

Run: python -m pytest tests/test_v7_simulator_audit.py -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neurobranch.v6.world_model import NeuralWorldModel

MODEL = Path(__file__).resolve().parents[2] / '.research' / 'neurobranch-v6' / 'models' / 'v6_world_model.npz'


@pytest.fixture(scope='module')
def model():
    return NeuralWorldModel.load(MODEL)


def test_transition_matrix_matches_the_declared_recursion(model):
    """F applied to a state must reproduce sum_k D_k y_{t-k+1} + W z by hand."""
    rng = np.random.default_rng(0)
    n, L = model.n, model.L
    x = rng.standard_normal(model.dim)
    y_blocks = [x[k * n:(k + 1) * n] for k in range(L)]
    z = x[L * n:]
    manual = np.zeros(n)
    for k in range(L):
        manual += model.D[k] @ y_blocks[k]
    if z.size:
        manual += model.W @ z
    assert np.allclose((model.F @ x)[:n], manual, atol=1e-8)


def test_stationary_covariance_solves_the_lyapunov_equation(model):
    S = model.S
    resid = S - model.F @ S @ model.F.T - model.Qa
    assert np.max(np.abs(resid)) < 1e-6
    assert np.linalg.eigvalsh(S).min() > -1e-9


def test_spectral_radius_is_independently_reproducible(model):
    rho = np.max(np.abs(np.linalg.eigvals(model.F)))
    assert abs(rho - model.diagnose()['spectral_radius']) < 1e-8
    assert rho < 1.0


def test_filter_matches_an_independent_kalman_recursion(model):
    """Re-implement the recursion from the state-space matrices and compare posterior means and covariances."""
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((60, model.n)) * 0.5
    out = model.filter(Y)
    x = np.zeros(model.dim)
    x[:model.n] = Y[0] - model.history_mean
    P = model.S.copy()
    for t in range(len(Y)):
        if t > 0:
            x = model.F @ x
            P = model.F @ P @ model.F.T + model.Qa
        innov = Y[t] - model.history_mean - model.H @ x
        Sv = model.H @ P @ model.H.T + model.R
        K = P @ model.H.T @ np.linalg.inv(Sv)
        x = x + K @ innov
        P = P - K @ model.H @ P
        P = 0.5 * (P + P.T)
        assert np.allclose(out['x'][t], x, atol=1e-7), t
        assert np.allclose(out['P'][t], P, atol=1e-7), t


def test_forecast_covariance_matches_propagation(model):
    """The spread of a noiseless-mean forecast ensemble must follow F^h P F^hT + sum_k F^k Q F^kT."""
    rng = np.random.default_rng(2)
    history = rng.standard_normal((12, model.n)) * 0.5
    h = 3
    post = model.initialise_from_history(history)
    F, Qa = model.F, model.Qa
    P = post['cov'].copy()
    for _ in range(h):
        P = F @ P @ F.T + Qa
    samples = model.forecast(history, h, n_samples=2000, seed=3, add_noise=False)
    emp = np.cov(samples[:, h - 1, :].T)
    assert emp.shape == (model.n, model.n)
    # compare total variance rather than every entry: the ensemble is finite
    ratio = float(np.trace(emp) / np.trace(P[:model.n, :model.n]))
    assert 0.9 < ratio < 1.1, ratio


def test_calibration_on_data_generated_from_the_model(model):
    sim = model.sample_trajectories(T=400, n_samples=4, seed=5)
    out = model.calibrate([sim[i] for i in range(sim.shape[0])], levels=(0.5, 0.9))
    assert 0.42 < out['coverage']['0.5'] < 0.58
    assert 0.85 < out['coverage']['0.9'] < 0.95


def test_random_numbers_are_seeded_and_independent(model):
    a = model.sample_trajectories(T=20, n_samples=2, seed=11)
    b = model.sample_trajectories(T=20, n_samples=2, seed=11)
    c = model.sample_trajectories(T=20, n_samples=2, seed=12)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_branches_are_independent_without_crn(model):
    rng = np.random.default_rng(7)
    prefix = rng.standard_normal((10, model.n)) * 0.5
    out = model.branch(prefix, horizon=6, n_branches=300, seed=8, crn=False)
    final = out['branches'][:, -1, :]
    corr = np.corrcoef(final.T)
    off = corr[~np.eye(model.n, dtype=bool)]
    assert abs(float(np.mean(off))) < 0.05
    assert out['final_spread'] > 0


def test_crn_reduces_paired_variance_without_collapsing_the_ensemble(model):
    rng = np.random.default_rng(9)
    prefix = rng.standard_normal((10, model.n)) * 0.5
    crn = model.branch(prefix, horizon=6, n_branches=200, seed=10, crn=True)
    ind = model.branch(prefix, horizon=6, n_branches=200, seed=10, crn=False)
    assert crn['final_spread'] > 1e-6          # the ensemble must not collapse
    assert ind['final_spread'] > crn['final_spread']


def test_serialization_round_trip(tmp_path, model):
    p = tmp_path / 'm.npz'
    model.save(p)
    other = NeuralWorldModel.load(p)
    rng = np.random.default_rng(12)
    history = rng.standard_normal((10, model.n)) * 0.5
    a = model.forecast(history, 4, n_samples=3, seed=13)
    b = other.forecast(history, 4, n_samples=3, seed=13)
    assert np.array_equal(a, b)
    assert other.parameter_count() == model.parameter_count()


def test_missing_observations_widen_intervals_and_stay_finite(model):
    rng = np.random.default_rng(14)
    history = rng.standard_normal((12, model.n)) * 0.5
    mask = np.ones_like(history, dtype=bool)
    mask[:, ::2] = False
    full = model.initialise_from_history(history)
    part = model.initialise_from_history(history, mask=mask)
    assert np.all(np.isfinite(part['mean']))
    assert np.all(np.isfinite(part['cov']))
    assert float(np.trace(part['cov'])) > float(np.trace(full['cov']))

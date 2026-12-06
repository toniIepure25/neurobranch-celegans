"""Independent reference and property tests for the V13-A audit."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from neurobranch.metric_audit.reference import (
    ac1,
    analytic_crps,
    analytic_expected_temporal_variance,
    coverage_marginal,
    coverage_simultaneous,
    coverage_trajectory_cholesky,
    energy_score,
    gaussian_nll,
    joint_law,
    lagged_covariance,
    temporal_variance_explicit,
    variogram_score,
)


def _law(seed=0):
    A = np.array([[0.8, 0.1], [0.0, 0.6]])
    G = np.eye(2)
    Q = np.array([[0.5, 0.1], [0.1, 0.3]])
    P0 = np.array([[1.0, 0.2], [0.2, 0.5]])
    H = np.array([[1.0, 0.0], [0.3, 1.0]])
    R = np.array([[0.2, 0.0], [0.0, 0.1]])
    offset = np.array([3.0, -1.0])
    x0 = np.array([0.5, -0.2])
    law = joint_law(A, G, Q, P0, H, R, offset, x0, 5)
    return law


def test_covariance_matches_monte_carlo():
    law = _law()
    rng = np.random.default_rng(1)
    S = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=200_000)
    emp = np.cov(S, rowvar=False, ddof=1)
    assert np.max(np.abs(emp - law.joint_covariance)) < 0.03
    assert np.allclose(law.joint_covariance, law.joint_covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(law.joint_covariance).min() > -1e-10


def test_analytic_expected_temporal_variance_matches_mc():
    law = _law()
    rng = np.random.default_rng(2)
    S = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=60_000).reshape(-1, 5, 2)
    for unit in range(2):
        vals = []
        for member in range(0, 60_000, 2):
            x = S[member, :, unit]
            vals.append(np.var(x, ddof=1))
        an = analytic_expected_temporal_variance(law.means, law.joint_covariance, unit, 5)
        assert abs(np.mean(vals) - an) < 0.02


def test_absolute_coordinate_region_with_nonzero_mean():
    mean = np.array([10.0])
    cov = np.array([[1.0]])
    assert coverage_marginal(np.array([11.64]), mean, cov, 0.90) == 1.0
    # The historical defect would pass truth-mean as if it were an absolute target.
    assert coverage_marginal(np.array([1.64]), mean, cov, 0.90) == 0.0
    assert coverage_simultaneous(np.array([11.64]), mean, cov, 0.90) is True
    assert coverage_simultaneous(np.array([1.64]), mean, cov, 0.90) is False


def test_singular_support_off_support_fails():
    mean = np.zeros(2)
    cov = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert coverage_simultaneous(np.array([0.0, 0.0]), mean, cov, 0.90) is True
    assert coverage_simultaneous(np.array([1.0, 0.0]), mean, cov, 0.90) is True  # on support, inside radius
    assert coverage_simultaneous(np.array([0.0, 1.0]), mean, cov, 0.90) is False  # off support
    assert coverage_simultaneous(np.array([2.0, 0.0]), mean, cov, 0.90) is False  # on support, outside radius


def test_trajectory_cholesky_matches_support_region():
    law = _law()
    for k in range(5):
        target = law.joint_mean + 0.2 * np.sin(np.arange(law.joint_mean.size) + k)
        assert coverage_trajectory_cholesky(target, law.joint_mean, law.joint_covariance) == coverage_simultaneous(
            target, law.joint_mean, law.joint_covariance
        )


def test_known_scores():
    assert gaussian_nll(np.array([0.0]), np.array([0.0]), np.array([[1.0]]), ridge=0.0) == pytest.approx(
        0.5 * np.log(2 * np.pi), abs=1e-14
    )
    # Numerical CRPS integral for N(0,1) at y=0.
    def integrand(x):
        F = norm.cdf(x)
        return (F - (x >= 0)) ** 2
    num = quad(integrand, -12, 12, limit=500)[0]
    assert analytic_crps(np.array([0.0]), np.array([1.0]), np.array([0.0])) == pytest.approx(num, abs=2e-6)
    # With self-pairs the finite-ensemble estimator is 0.5; the unbiased cross-pair estimator is 0.
    assert energy_score(np.array([[0.0], [2.0]]), np.array([1.0])) == pytest.approx(0.5, abs=1e-14)
    assert energy_score(np.array([[0.0], [2.0]]), np.array([1.0]), unbiased=True) == pytest.approx(0.0, abs=1e-14)
    assert variogram_score(np.array([[0.0, 2.0]]), np.array([1.0, 1.0])) == pytest.approx(2.0, abs=1e-14)
    assert variogram_score(np.array([[0.0, 2.0], [1.0, 3.0]]), np.array([1.0, 1.0])) == pytest.approx(2.0, abs=1e-14)


def test_temporal_variance_explicit_and_analytic():
    rng = np.random.default_rng(3)
    S = rng.normal(size=(10, 7, 3))
    v = temporal_variance_explicit(S)
    assert v["simulated"] == pytest.approx(float(np.mean(np.var(S, axis=1, ddof=1))), abs=1e-14)
    O = rng.normal(size=(7, 3))
    vo = temporal_variance_explicit(S, observed=O)
    assert vo["observed"] == pytest.approx(float(np.mean(np.var(O, axis=0, ddof=1))), abs=1e-14)


def test_translation_and_scale_properties():
    rng = np.random.default_rng(4)
    S = rng.normal(size=(20, 5))
    y = rng.normal(size=5)
    e0 = energy_score(S, y)
    assert energy_score(S + 7.0, y + 7.0) == pytest.approx(e0, abs=1e-12)
    assert energy_score(3.0 * S, 3.0 * y) == pytest.approx(3.0 * e0, abs=1e-12)
    v0 = variogram_score(S, y)
    assert variogram_score(S + 7.0, y + 7.0) == pytest.approx(v0, abs=1e-12)
    assert variogram_score(2.0 * S, 2.0 * y) == pytest.approx(2.0 * v0, abs=1e-12)


def test_neuron_permutation_invariance():
    rng = np.random.default_rng(5)
    S = rng.normal(size=(20, 6))
    y = rng.normal(size=6)
    perm = np.array([3, 0, 5, 1, 4, 2])
    assert energy_score(S[:, perm], y[perm]) == pytest.approx(energy_score(S, y), abs=1e-12)
    assert variogram_score(S[:, perm], y[perm]) == pytest.approx(variogram_score(S, y), abs=1e-12)


def test_ensemble_permutation_invariance():
    rng = np.random.default_rng(6)
    S = rng.normal(size=(20, 4))
    y = rng.normal(size=4)
    p = rng.permutation(20)
    assert energy_score(S[p], y) == pytest.approx(energy_score(S, y), abs=1e-12)
    assert variogram_score(S[p], y) == pytest.approx(variogram_score(S, y), abs=1e-12)


def test_lagged_covariance_centering_difference_is_small_but_real():
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=(100, 3)), axis=0)
    a = lagged_covariance(x, 1, center="split")
    b = lagged_covariance(x, 1, center="common")
    assert np.isfinite(a) and np.isfinite(b)
    assert a != pytest.approx(b, abs=1e-16)


def test_ac1_constant_signal_is_nan_not_zero():
    assert np.isnan(ac1(np.ones((10, 2))))


def test_nll_ridge_is_small_perturbation():
    rng = np.random.default_rng(8)
    S = np.eye(3) + 0.01 * rng.normal(size=(3, 3))
    S = S @ S.T
    a = gaussian_nll(np.zeros(3), np.ones(3), S, ridge=0.0)
    b = gaussian_nll(np.zeros(3), np.ones(3), S, ridge=1e-10)
    assert abs(a - b) < 1e-8

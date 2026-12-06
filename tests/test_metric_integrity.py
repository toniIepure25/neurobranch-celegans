from __future__ import annotations

import numpy as np
import pytest

from neurobranch.metric_integrity import (
    CovarianceError,
    empirical_region,
    ensemble_predictive_variance,
    marginal_coverage,
    monte_carlo_summary,
    nominal_coverage_check,
    predictive_law,
    process_noise_covariance,
    propagate_state_moments,
    region_coverage,
    simultaneous_region,
    stationary_covariance,
    stationary_process_variance,
    trajectory_region,
    var_companion,
    within_trajectory_temporal_variance,
)
from neurobranch.metric_integrity.coverage import GaussianRegion
from neurobranch.metric_integrity.variance import compare_variance_estimates


def _constant_formula(A, Q, P0, h):
    A = np.asarray(A, float)
    Q = np.asarray(Q, float)
    P0 = np.asarray(P0, float)
    Ah = np.linalg.matrix_power(A, h)
    out = Ah @ P0 @ Ah.T
    for j in range(h):
        Aj = np.linalg.matrix_power(A, j)
        out = out + Aj @ Q @ Aj.T
    return out


def test_constant_scalar_ar1_matches_closed_form():
    law = predictive_law(0.8, 0.3, np.array([[0.7]]), 6)
    for h in range(1, 7):
        expected = _constant_formula([[0.8]], [[0.3]], [[0.7]], h)
        np.testing.assert_allclose(law.state_covariances[h], expected, atol=1e-12)


def test_random_walk_covariance_is_h_q():
    Q = 0.4
    law = predictive_law(1.0, Q, np.array([[0.0]]), 10)
    for h in range(1, 11):
        np.testing.assert_allclose(law.state_covariances[h], [[h * Q]], atol=1e-12)


def test_known_initial_state_removes_initial_uncertainty():
    Q = np.array([[0.2, 0.0], [0.0, 0.1]])
    A = np.array([[0.7, 0.1], [0.0, 0.6]])
    known = predictive_law(A, Q, np.zeros((2, 2)), 1)
    np.testing.assert_allclose(known.covariances[0], Q, atol=1e-12)
    uncertain = predictive_law(A, Q, np.eye(2), 1)
    assert np.trace(uncertain.covariances[0]) > np.trace(known.covariances[0])


def test_process_noise_loading_maps_to_full_state_covariance():
    Q = np.array([[0.2]])
    G = np.array([[1.0], [1.0]])
    Qs = process_noise_covariance(Q, G)
    np.testing.assert_allclose(Qs, np.array([[0.2, 0.2], [0.2, 0.2]]), atol=1e-12)
    with pytest.raises(CovarianceError):
        process_noise_covariance(Q, np.ones((2, 2)))


def test_observation_noise_is_not_process_noise():
    A = np.array([[0.8]])
    Q = np.array([[0.2]])
    R = np.array([[0.7]])
    law = predictive_law(A, Q, np.array([[0.3]]), 2, C=np.array([[2.0]]), R=R)
    # h1: C (A P0 A' + Q) C' + R
    expected_1 = 4.0 * (0.64 * 0.3 + 0.2) + 0.7
    np.testing.assert_allclose(law.covariances[0], [[expected_1]], atol=1e-12)
    # Off-diagonal blocks contain no observation noise.
    np.testing.assert_allclose(law.joint_covariance[0, 1], 2.0 * 2.0 * 0.8 * (0.64 * 0.3 + 0.2), atol=1e-12)
    # Observation noise is added once to each diagonal block.
    assert law.joint_covariance[0, 0] == pytest.approx(expected_1)


def test_stable_multivariate_var_and_companion():
    A1 = np.array([[0.6, 0.2], [0.1, 0.5]])
    Q = np.array([[0.3, 0.05], [0.05, 0.2]])
    F, Qs, C, _ = var_companion([A1], Q)
    P = stationary_covariance(F, Qs)
    law = predictive_law(F, Qs, P, 5, C=C, R=np.zeros((2, 2)))
    for h in range(1, 6):
        np.testing.assert_allclose(law.state_covariances[h], P, atol=1e-9)
    # Cross-horizon blocks equal F^(i-j) P, not zero.
    for i in range(1, 6):
        for j in range(1, i + 1):
            block = law.joint_covariance[(i - 1) * 2 : i * 2, (j - 1) * 2 : j * 2]
            expected = np.linalg.matrix_power(F, i - j) @ P
            np.testing.assert_allclose(block, expected, atol=1e-9)


def test_nonnormal_transition_matches_recursion():
    A = np.array([[0.8, 0.9], [0.0, 0.7]])
    Q = np.array([[0.1, 0.02], [0.02, 0.2]])
    P0 = np.array([[0.5, 0.1], [0.1, 0.4]])
    law = predictive_law(A, Q, P0, 8)
    P = P0.copy()
    for h in range(1, 9):
        P = A @ P @ A.T + Q
        np.testing.assert_allclose(law.state_covariances[h], P, atol=1e-11)


def test_near_unit_root_is_finite_and_flagged_by_stationary_solver():
    law = predictive_law(0.999, 1e-3, np.array([[0.0]]), 20)
    assert np.isfinite(law.state_covariances).all()
    assert law.state_covariances[-1, 0, 0] > law.state_covariances[1, 0, 0]
    # The stationary solve is allowed at rho<1 but must be finite.
    P = stationary_covariance(np.array([[0.999]]), np.array([[1e-3]]))
    assert np.isfinite(P).all()
    with pytest.raises(CovarianceError):
        stationary_covariance(np.array([[1.0]]), np.array([[1e-3]]))


def test_time_varying_transitions_and_cross_covariance():
    A = np.array([[[0.5, 0.0], [0.0, 0.6]], [[0.9, 0.1], [0.0, 0.8]], [[0.7, 0.0], [0.2, 0.5]]])
    Q = np.array([np.eye(2) * 0.1, np.eye(2) * 0.2, np.eye(2) * 0.3])
    P0 = np.eye(2) * 0.5
    law = predictive_law(A, Q, P0, 3)
    P = [P0]
    for k in range(3):
        P.append(A[k] @ P[-1] @ A[k].T + Q[k])
    for h in range(4):
        np.testing.assert_allclose(law.state_covariances[h], P[h], atol=1e-11)
    # Cov(x_1,x_2) = P_1 A[1]^T; Cov(x_1,x_3) = P_1 A[1]^T A[2]^T.
    np.testing.assert_allclose(law.joint_covariance[0:2, 2:4], P[1] @ A[1].T, atol=1e-11)
    np.testing.assert_allclose(law.joint_covariance[0:2, 4:6], P[1] @ A[1].T @ A[2].T, atol=1e-11)


def test_rank_deficient_covariance_and_support():
    Q = np.array([[0.3, 0.0], [0.0, 0.0]])
    law = predictive_law(np.eye(2) * 0.9, Q, np.zeros((2, 2)), 4)
    region = trajectory_region(law.means, law.joint_covariance, 0.90)
    assert region.rank == 4  # one stochastic dimension at each of four steps
    assert region.summary()["singular"] is True
    on_support = law.joint_mean.copy()
    on_support[0] = 0.1
    off_support = law.joint_mean.copy()
    off_support[1] = 1e-3
    assert region.contains(on_support)
    assert not region.contains(off_support)


def test_full_joint_covariance_is_not_block_diagonal():
    A = 0.9
    law = predictive_law(A, 0.5, np.array([[0.2]]), 5)
    off = law.joint_covariance - np.diag(np.diag(law.joint_covariance))
    assert np.max(np.abs(off)) > 0.1
    blockdiag = np.diag(np.diag(law.joint_covariance))
    assert np.linalg.norm(law.joint_covariance - blockdiag) > 1.0


def test_marginal_and_simultaneous_coverage_have_different_events():
    rng = np.random.default_rng(11)
    n = 20_000
    mean = np.zeros(2)
    cov = np.eye(2)
    samples = rng.multivariate_normal(mean, cov, size=n)
    marg = marginal_coverage(samples, mean, cov, 0.90)
    assert 0.895 <= marg["mean_marginal_coverage"] <= 0.905
    # Independent marginals: all-marginal event is 0.9**2, not 0.9.
    assert 0.805 <= marg["all_marginal_event"] <= 0.815
    assert abs(marg["all_marginal_event"] - 0.90) > 0.05

    region = simultaneous_region(mean, cov, 0.90)
    summary = nominal_coverage_check(samples, region, nominal=0.90, tolerance=0.02)
    assert summary["passes"], summary


def test_joint_trajectory_region_is_calibrated_and_diagonal_is_not():
    rng = np.random.default_rng(12)
    A = 0.98
    law = predictive_law(A, 0.2, np.array([[0.1]]), 10)
    n = 20_000
    samples = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=n)
    region = trajectory_region(law.means, law.joint_covariance, 0.90)
    summary = nominal_coverage_check(samples, region, nominal=0.90, tolerance=0.02)
    assert summary["passes"], summary

    diagonal = np.diag(np.diag(law.joint_covariance))
    wrong = trajectory_region(law.means, diagonal, 0.90)
    assert region_coverage(samples, wrong) < 0.84


def test_fixed_one_step_covariance_is_detected_as_wrong_at_h5():
    rng = np.random.default_rng(13)
    law = predictive_law(0.98, 0.2, np.array([[0.1]]), 10)
    n = 20_000
    samples = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=n)
    # A defective evaluator: same h1 covariance at every horizon.
    q1 = law.covariances[0]
    defective = GaussianRegion(
        np.zeros(10), np.kron(np.eye(10), q1), level=0.90, kind="fixed_q_at_all_horizons"
    )
    correct = trajectory_region(law.means, law.joint_covariance, 0.90)
    assert region_coverage(samples, correct) >= 0.88
    assert region_coverage(samples, defective) < 0.45


def test_observation_noise_omission_is_detected():
    rng = np.random.default_rng(14)
    A, Q, R = 0.8, 0.1, 0.9
    law = predictive_law(A, Q, np.array([[0.1]]), 1, C=np.array([[1.0]]), R=np.array([[R]]))
    samples = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=20_000)
    correct = simultaneous_region(law.means[0], law.covariances[0], 0.90)
    wrong = simultaneous_region(law.means[0], np.array([[Q]]), 0.90)
    assert nominal_coverage_check(samples, correct, nominal=0.90, tolerance=0.02)["passes"]
    assert region_coverage(samples, wrong) < 0.65


def test_variance_estimands_cannot_be_compared_when_conditioning_differs():
    rng = np.random.default_rng(15)
    samples = rng.normal(size=(4000, 5, 3))
    ens = ensemble_predictive_variance(samples, horizon=5)
    within = within_trajectory_temporal_variance(samples)
    comparison = compare_variance_estimates(ens, within)
    assert comparison["comparable"] is False
    assert comparison["ratio"] is None
    assert "estimand" in comparison["mismatches"]

    # Same named estimator on the same horizon is comparable.
    same = compare_variance_estimates(ens, ensemble_predictive_variance(samples, horizon=5))
    assert same["comparable"] is True
    assert same["ratio"] == pytest.approx(1.0)


def test_within_single_horizon_is_unsupported():
    rng = np.random.default_rng(16)
    est = within_trajectory_temporal_variance(rng.normal(size=(10, 4, 2)), horizon=1)
    assert est.supported is False
    assert "single horizon" in est.reason


def test_empirical_region_is_labelled_descriptive():
    rng = np.random.default_rng(18)
    samples = rng.normal(size=(5000, 2))
    region = empirical_region(samples, 0.90)
    assert region.kind == "empirical_gaussian_ellipsoid"
    assert region.rank == 2
    cov = region_coverage(samples, region)
    assert 0.88 <= cov <= 0.92


def test_stationary_process_variance_and_unsupported_case():
    A = np.array([[0.8]])
    Q = np.array([[0.3]])
    est = stationary_process_variance(A, Q)
    assert est.supported is True
    assert est.value == pytest.approx(0.3 / (1 - 0.64), rel=1e-10)
    bad = stationary_process_variance(np.array([[1.0]]), Q)
    assert bad.supported is False


def test_monte_carlo_summary_reports_uncertainty():
    s = monte_carlo_summary(900, 1000)
    assert s["coverage"] == pytest.approx(0.9)
    assert s["standard_error"] > 0
    assert s["ci_low"] < 0.9 < s["ci_high"]


def test_negative_covariance_is_rejected():
    with pytest.raises(CovarianceError):
        GaussianRegion(np.zeros(2), np.array([[1.0, 2.0], [2.0, 1.0]]), 0.9)
    with pytest.raises(CovarianceError):
        propagate_state_moments(0.9, -1.0, np.zeros((1, 1)), 2)


def test_cross_covariance_matches_sample_covariance():
    rng = np.random.default_rng(17)
    A = 0.8
    law = predictive_law(A, 0.4, np.array([[0.2]]), 4)
    n = 80_000
    x = rng.normal(scale=np.sqrt(0.2), size=(n, 1))
    xs = [x.copy()]
    for _ in range(4):
        x = A * x + rng.normal(scale=np.sqrt(0.4), size=(n, 1))
        xs.append(x.copy())
    # Cov(x_4, x_2) = A^(4-2) P_2
    empirical = np.cov(xs[4][:, 0], xs[2][:, 0], ddof=1)[0, 1]
    assert empirical == pytest.approx(law.joint_covariance[3, 1], abs=0.03)

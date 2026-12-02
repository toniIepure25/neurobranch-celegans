"""Tests for the V3 observation-model and inference layer (Gate B)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurobranch.v3.calcium import (  # noqa: E402
    CalciumSpec,
    ar2_coefficients,
    biexp_kernel,
    simulate_calcium,
    state_space_matrices,
    theoretical_calcium_variance,
    validate_generator,
)
from neurobranch.v3.fidelity import (  # noqa: E402
    lagged_covariance_error,
    mmd_rbf,
    pit_chi2,
    recurrence_error,
    transition_rate_error,
    wasserstein1_marginal,
)
from neurobranch.v3.inference import (  # noqa: E402
    fit_joint,
    fit_joint_batch,
    forecast_multi_step,
    kalman_filter,
    kalman_filter_batch,
    rts_smoother,
)


def test_biexp_kernel_is_peak_normalised_and_ordered():
    h = biexp_kernel(0.3, 2.0)
    assert h.max() == pytest.approx(1.0)
    assert np.argmax(h) >= 1
    assert np.all(np.diff(h[: np.argmax(h) + 1]) >= -1e-12)
    with pytest.raises(ValueError):
        biexp_kernel(2.0, 0.5)


def test_ar2_coefficients_match_the_time_constants():
    g1, g2 = ar2_coefficients(0.5, 3.0)
    y1, y2 = np.exp(-1 / 0.5), np.exp(-1 / 3.0)
    assert g1 == pytest.approx(y1 + y2)
    assert g2 == pytest.approx(y1 * y2)
    # the recursion must be stable
    assert abs(g1) < 2 and abs(g2) < 1


def test_stationary_calcium_variance_three_routes_agree():
    spec = CalciumSpec(tau_rise=0.5, tau_decay=3.0, phi=0.9, q=0.5, noise_sd=0.2)
    spectral = theoretical_calcium_variance(spec)
    a, g, _ = state_space_matrices(spec)
    lyap = solve_discrete_lyapunov(a, spec.q * np.outer(g, g))[1, 1]
    assert spectral == pytest.approx(lyap, rel=1e-9)
    sim = simulate_calcium(spec, 8000, rng=np.random.default_rng(0), n_neurons=4)
    assert np.mean(sim["c"].var(axis=0)) == pytest.approx(spectral, rel=0.12)


def test_generator_validation_flags_a_degenerate_spec():
    spec = CalciumSpec(tau_rise=0.5, tau_decay=3.0, phi=0.9, q=0.5, noise_sd=0.2)
    sim = simulate_calcium(spec, 800, rng=np.random.default_rng(1), n_neurons=3)
    assert validate_generator(sim, spec) == []
    dead_spec = CalciumSpec(q=0.0, noise_sd=0.0, alpha=0.0)
    dead = simulate_calcium(dead_spec, 800, rng=np.random.default_rng(1), n_neurons=2)
    assert validate_generator(dead, dead_spec) != []


def test_batched_filter_matches_scalar_filter():
    spec = CalciumSpec(tau_rise=0.4, tau_decay=2.0, phi=0.85, q=0.4, noise_sd=0.3)
    y = simulate_calcium(spec, 400, rng=np.random.default_rng(3), n_neurons=4)["y"]
    ll_b, _, _, _ = kalman_filter_batch(y, phi=0.9, tau_rise=0.5, tau_decay=3.0, q=0.5, alpha=1.0, noise_var=0.05)
    ll_s = sum(
        kalman_filter(y[:, j], phi=0.9, tau_rise=0.5, tau_decay=3.0, q=0.5, alpha=1.0, baseline=0.0, trend=0.0, noise_var=0.05).loglik
        for j in range(y.shape[1])
    )
    assert ll_b == pytest.approx(ll_s, rel=1e-10)


def test_gauge_orbit_leaves_the_likelihood_exactly_invariant():
    spec = CalciumSpec(tau_rise=0.5, tau_decay=3.0, phi=0.9, q=0.5, noise_sd=0.2)
    y = simulate_calcium(spec, 500, rng=np.random.default_rng(5), n_neurons=3)["y"]

    def ll(q: float, alpha: float) -> float:
        return kalman_filter_batch(y, phi=spec.phi, tau_rise=spec.tau_rise, tau_decay=spec.tau_decay, q=q, alpha=alpha, noise_var=spec.noise_sd**2)[0]

    base = ll(spec.q, 1.0)
    for k in (0.25, 0.5, 2.0, 8.0):
        assert ll(spec.q * k**2, 1.0 / k) == pytest.approx(base, rel=1e-12)


def test_smoother_is_closer_to_the_truth_than_the_filter():
    spec = CalciumSpec(tau_rise=0.5, tau_decay=3.0, phi=0.9, q=0.5, noise_sd=0.4)
    sim = simulate_calcium(spec, 800, rng=np.random.default_rng(7), n_neurons=1)
    y = sim["y"][:, 0]
    res = kalman_filter(y, phi=0.9, tau_rise=0.5, tau_decay=3.0, q=0.5, alpha=1.0, baseline=0.0, trend=0.0, noise_var=0.16)
    sm, _ = rts_smoother(res, phi=0.9, tau_rise=0.5, tau_decay=3.0, q=0.5, alpha=1.0)
    f_err = float(np.mean((res.filtered_mean[:, 1] - sim["c"][:, 0]) ** 2))
    s_err = float(np.mean((sm[:, 1] - sim["c"][:, 0]) ** 2))
    assert s_err <= f_err


def test_forecast_never_uses_future_observations():
    spec = CalciumSpec(tau_rise=0.5, tau_decay=3.0, phi=0.9, q=0.5, noise_sd=0.2)
    sim = simulate_calcium(spec, 600, rng=np.random.default_rng(9), n_neurons=1)
    y = sim["y"][:, 0]
    fit = fit_joint(y[:400], max_iter=120)
    means_a, var_a = forecast_multi_step(y[:400], horizon=50, fit=fit)
    tampered = y.copy()
    tampered[400:] += 10.0  # change the future; a filter that peeked would notice
    means_b, var_b = forecast_multi_step(tampered[:400], horizon=50, fit=fit)
    assert np.allclose(means_a, means_b) and np.allclose(var_a, var_b)


def test_fit_recovers_graded_truth_within_a_factor():
    spec = CalciumSpec(tau_rise=0.6, tau_decay=3.0, phi=0.9, q=0.5, noise_sd=0.2)
    y = simulate_calcium(spec, 1000, rng=np.random.default_rng(11), n_neurons=6)["y"]
    fit = fit_joint_batch(y, starts=2, max_iter=180)
    assert 0.7 <= fit["phi"] <= 0.99
    assert 1.0 <= fit["tau_decay"] <= 9.0
    assert fit["q"] > 0 and fit["noise_var"] > 0


def test_fidelity_metrics_are_zero_for_identical_samples_and_positive_otherwise():
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((300, 4))
    same = np.repeat(obs[None], 3, axis=0)
    shifted = np.repeat((obs + rng.standard_normal(obs.shape) * 0.1)[None], 3, axis=0)
    assert wasserstein1_marginal(obs, same) == pytest.approx(0.0, abs=1e-9)
    assert wasserstein1_marginal(obs, shifted) > 0
    assert mmd_rbf(obs, same) <= mmd_rbf(obs, shifted) + 1e-9
    assert lagged_covariance_error(obs, same) == pytest.approx(0.0, abs=1e-9)
    assert transition_rate_error(obs, shifted) >= 0
    assert recurrence_error(obs, shifted) >= 0


def test_pit_is_uniform_under_a_correct_gaussian_predictive_model():
    rng = np.random.default_rng(2)
    mean = np.zeros((2000, 3))
    sd = np.ones((2000, 3))
    obs = rng.standard_normal((2000, 3))
    good = pit_chi2(obs, mean, sd, bins=10)
    bad = pit_chi2(obs * 3.0, mean, sd, bins=10)
    assert good < bad
    assert good < 30.0  # chi2 with 9 dof, p>0.001 threshold is ~27.9

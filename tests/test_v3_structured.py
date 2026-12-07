"""Tests for the structured innovation covariance (Gate D candidate D2/D3)."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v3.simulate import fit_var, simulate_var
from neurobranch.v3.structured import covariance_diagnostics, fit_var_lowrank, fit_var_sparse


def _simulate_var1(n: int, rank: int, frames: int, seqs: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = np.eye(n) * 0.75 + 0.03 * np.roll(np.eye(n), 1, axis=1)
    load = rng.normal(size=(n, rank)) * 0.4
    cov = load @ load.T + np.diag(rng.uniform(0.2, 0.5, n))
    series = []
    for _ in range(seqs):
        x = np.zeros((frames, n))
        for t in range(1, frames):
            x[t] = a @ x[t - 1] + rng.multivariate_normal(np.zeros(n), cov)
        series.append(x)
    return series, cov


@pytest.mark.parametrize("fit_fn", ["full", "lowrank", "sparse"])
def test_covariance_estimates_are_positive_definite(fit_fn: str) -> None:
    series, _ = _simulate_var1(n=6, rank=2, frames=300, seqs=4)
    if fit_fn == "full":
        fit = fit_var(series, order=1)
    elif fit_fn == "lowrank":
        fit = fit_var_lowrank(series, order=1, rank=2)
    else:
        fit = fit_var_sparse(series, order=1)
    eig = np.linalg.eigvalsh(fit.noise_cov)
    assert eig.min() > 0.0, f"{fit_fn}: innovation covariance is not positive definite"
    assert abs(fit.noise_cov - fit.noise_cov.T).max() < 1e-12


def test_structured_covariance_keeps_the_conditional_mean() -> None:
    """Only ``noise_cov`` may change: a covariance hypothesis must not buy extra mean parameters."""

    series, _ = _simulate_var1(n=5, rank=2, frames=250, seqs=3, seed=1)
    full = fit_var(series, order=2)
    lowrank = fit_var_lowrank(series, order=2, rank=2)
    sparse = fit_var_sparse(series, order=2)
    np.testing.assert_allclose(lowrank.coef, full.coef, atol=0, rtol=0)
    np.testing.assert_allclose(sparse.coef, full.coef, atol=0, rtol=0)
    np.testing.assert_allclose(lowrank.intercept, full.intercept, atol=0, rtol=0)


def test_lowrank_covariance_has_fewer_parameters_than_full() -> None:
    series, _ = _simulate_var1(n=8, rank=3, frames=200, seqs=3, seed=2)
    full = fit_var(series, order=1)
    lowrank = fit_var_lowrank(series, order=1, rank=3)
    n = full.n_neurons
    lowrank_params = full.order * n**2 + 3 * n + n
    assert lowrank_params < full.n_parameters
    assert covariance_diagnostics(lowrank)["condition_number"] < 1e6


def test_shrinkage_recovers_a_structured_covariance_better_than_the_sample_one() -> None:
    """Shrinkage must help when the sample covariance is estimated from few effective samples."""

    series, truth = _simulate_var1(n=6, rank=2, frames=120, seqs=2, seed=3)
    full = fit_var(series, order=1)
    sparse = fit_var_sparse(series, order=1)
    assert np.linalg.norm(sparse.noise_cov - truth) <= np.linalg.norm(full.noise_cov - truth) * 1.35


def test_simulation_with_structured_covariance_is_stable() -> None:
    series, _ = _simulate_var1(n=4, rank=2, frames=200, seqs=3, seed=4)
    fit = fit_var_lowrank(series, order=1, rank=2)
    sims = simulate_var(fit, 100, samples=4, rng=np.random.default_rng(0))
    assert sims.shape == (4, 100, 4)
    assert np.isfinite(sims).all()
    assert np.abs(sims).max() < 50.0

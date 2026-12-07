"""Tests for the V3 generative and diagnostic layer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurobranch.v3.simulate import (  # noqa: E402
    energy_score,
    fit_dynamic_factor,
    fit_var,
    lyapunov_residual,
    simulate_dynamic_factor,
    simulate_var,
    stationary_cov,
    trajectory_metrics,
    variogram_score,
)


def _simulate_true(a: np.ndarray, q: np.ndarray, n_steps: int, rng, n_seq: int = 3):
    n = a.shape[0]
    chol = np.linalg.cholesky(q)
    out = []
    for _ in range(n_seq):
        x = np.zeros((n_steps, n))
        for t in range(1, n_steps):
            x[t] = a @ x[t - 1] + chol @ rng.standard_normal(n)
        out.append(x)
    return out


def _stable_matrix(n: int, rng, radius: float = 0.8) -> np.ndarray:
    a = 0.6 * np.eye(n) + 0.1 * rng.standard_normal((n, n))
    return a * (radius / max(abs(np.linalg.eigvals(a))))


def test_fit_var_recovers_operator_and_noise():
    rng = np.random.default_rng(0)
    n = 5
    a = _stable_matrix(n, rng)
    q = np.diag([0.3] * n)
    seqs = _simulate_true(a, q, 4000, rng)
    fit = fit_var(seqs, order=1, ridge=1e-6)
    assert np.linalg.norm(fit.coef[0] - a) / np.linalg.norm(a) < 0.05
    assert np.linalg.norm(fit.noise_cov - q) / np.linalg.norm(q) < 0.10


def test_lyapunov_consistency_and_stationary_variance():
    rng = np.random.default_rng(1)
    n = 4
    a = _stable_matrix(n, rng)
    q = np.diag([0.5] * n)
    seqs = _simulate_true(a, q, 6000, rng)
    fit = fit_var(seqs, order=1, ridge=1e-6)
    assert lyapunov_residual(fit) < 1e-8
    p = stationary_cov(fit)[:n, :n]
    empirical = np.mean([s[500:].var(axis=0) for s in seqs], axis=0)
    assert np.allclose(np.diag(p), empirical, rtol=0.25)


def test_innovations_restore_variance_where_mean_rollout_cannot():
    """The V2 harness fed back the mean; this is the regression test for that defect."""

    rng = np.random.default_rng(2)
    n = 6
    a = _stable_matrix(n, rng)
    q = np.diag([0.4] * n)
    seqs = _simulate_true(a, q, 3000, rng)
    fit = fit_var(seqs, order=1, ridge=1e-6)
    truth = seqs[0][2000:2200]

    with_innovations = simulate_var(fit, 200, samples=24, rng=rng, history=seqs[0][1999:2000])
    ratio = with_innovations.var(axis=1).mean(axis=0).sum() / truth.var(axis=0).sum()
    assert 0.6 < ratio < 1.6

    mean_only = np.zeros((1, 200, n))
    hist = seqs[0][1999:2000].copy()
    for t in range(200):
        nxt = fit.intercept + hist[-1] @ fit.coef[0].T
        mean_only[0, t] = nxt
        hist = np.concatenate([hist, nxt[None, :]], axis=0)
    mean_ratio = mean_only.var(axis=1).mean(axis=0).sum() / truth.var(axis=0).sum()
    assert mean_ratio < 0.2, "the mean-only rollout must collapse, which is exactly the V2 defect"


def test_energy_score_properties():
    rng = np.random.default_rng(3)
    obs = rng.standard_normal((50, 4))
    exact = np.repeat(obs[None, ...], 8, axis=0)
    assert energy_score(obs, exact) == pytest.approx(0.0, abs=1e-9)
    tight = np.repeat(obs[None, ...], 8, axis=0) + 0.01 * rng.standard_normal((8, 50, 4))
    wide = np.repeat(obs[None, ...], 8, axis=0) + 3.0 * rng.standard_normal((8, 50, 4))
    assert energy_score(obs, tight) < energy_score(obs, wide)


def test_variogram_score_is_deterministic_given_seed():
    rng = np.random.default_rng(4)
    obs = rng.standard_normal((40, 6))
    samples = rng.standard_normal((6, 40, 6)) + obs[None, ...]
    a = variogram_score(obs, samples, seed=7)
    b = variogram_score(obs, samples, seed=7)
    assert a == pytest.approx(b)


def test_trajectory_metrics_excludes_constant_columns():
    rng = np.random.default_rng(5)
    obs = rng.standard_normal((100, 5))
    obs[:, 3] = 0.0  # zero-filled unlabelled column, as in the filled panel
    samples = np.repeat(obs[None, ...], 6, axis=0) + 0.5 * rng.standard_normal((6, 100, 5))
    metrics = trajectory_metrics(obs, samples)
    assert metrics["n_excluded"] == 1.0
    assert 0.5 < metrics["var_ratio"] < 2.0


def test_dynamic_factor_shapes_and_simulation():
    rng = np.random.default_rng(6)
    n = 8
    seqs = [rng.standard_normal((500, n)) for _ in range(2)]
    fit = fit_dynamic_factor(seqs, rank=3)
    assert fit.loadings.shape == (n, 3)
    assert fit.transition.shape == (3, 3)
    sim = simulate_dynamic_factor(fit, 100, samples=5, rng=rng, history=seqs[0][-16:])
    assert sim.shape == (5, 100, n)
    assert np.all(np.isfinite(sim))


def test_spectral_radius_detects_instability():
    rng = np.random.default_rng(7)
    n = 3
    a = 1.05 * np.eye(n)
    q = np.eye(n) * 0.1
    seqs = _simulate_true(a, q, 2000, rng)
    fit = fit_var(seqs, order=1, ridge=1e-8)
    assert fit.spectral_radius() > 1.0

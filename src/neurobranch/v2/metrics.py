"""Scoring rules and distributional diagnostics for NeuroBranch V2.

All scores are strictly proper where they claim to be (CRPS, energy score, NLL for a
Gaussian predictive), and every function returns a float computed over the *last two
axes* so that a caller can score per window, per animal or per horizon without
re-implementing the reduction.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "crps_gaussian",
    "nll_gaussian",
    "energy_score_gaussian",
    "coverage",
    "pit_values",
    "pit_histogram",
    "r2",
    "rmse",
    "mae",
    "acf_error",
    "covariance_error",
    "psd_error",
    "ensemble_crps",
    "ensemble_energy_score",
]


def _as3(y: np.ndarray, mean: np.ndarray, std: np.ndarray):
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    if y.shape != mean.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs mean {mean.shape}")
    return y, mean, np.maximum(std, 1e-9)


def crps_gaussian(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Closed-form CRPS for independent Gaussian predictives (mean over all entries)."""

    y, mean, sigma = _as3(y, mean, std)
    z = (y - mean) / sigma
    from math import erf, exp, pi, sqrt

    sqrt2 = sqrt(2.0)
    phi = np.exp(-0.5 * z * z) / sqrt(2.0 * pi)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt2))
    return float(np.mean(sigma * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / sqrt(pi))))


def nll_gaussian(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    y, mean, sigma = _as3(y, mean, std)
    return float(np.mean(0.5 * (np.log(2.0 * np.pi * sigma**2) + ((y - mean) / sigma) ** 2)))


def coverage(y: np.ndarray, mean: np.ndarray, std: np.ndarray, level: float) -> float:
    from statistics import NormalDist

    y, mean, sigma = _as3(y, mean, std)
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    return float(np.mean((y >= mean - z * sigma) & (y <= mean + z * sigma)))


def pit_values(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    from statistics import NormalDist

    y, mean, sigma = _as3(y, mean, std)
    nd = NormalDist()
    flat = ((y - mean) / sigma).ravel()
    return np.array([nd.cdf(v) for v in flat])


def pit_histogram(pits: np.ndarray, bins: int = 10) -> dict[str, object]:
    hist, edges = np.histogram(pits, bins=bins, range=(0.0, 1.0))
    expected = pits.size / bins
    return {
        "counts": hist.tolist(),
        "expected": expected,
        "chi2": float(np.sum((hist - expected) ** 2 / expected)),
        "max_abs_dev": float(np.max(np.abs(hist - expected) / expected)),
        "edges": edges.tolist(),
    }


def r2(y: np.ndarray, mean: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    ss_res = float(np.sum((y - mean) ** 2))
    ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot <= 0:
        return 1.0 if ss_res <= 0 else 0.0
    return 1.0 - ss_res / ss_tot


def rmse(y: np.ndarray, mean: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    return float(np.sqrt(np.mean((y - mean) ** 2)))


def mae(y: np.ndarray, mean: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    return float(np.mean(np.abs(y - mean)))


def acf_error(y: np.ndarray, mean: np.ndarray, max_lag: int = 10) -> float:
    """Mean absolute difference of the per-neuron autocorrelation, lags 1..max_lag."""

    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    errs = []
    for lag in range(1, max_lag + 1):
        a = _acf(y, lag)
        b = _acf(mean, lag)
        errs.append(np.mean(np.abs(a - b)))
    return float(np.mean(errs))


def _acf(x: np.ndarray, lag: int) -> np.ndarray:
    x = x - x.mean(axis=0, keepdims=True)
    num = np.mean(x[lag:] * x[:-lag], axis=0)
    den = np.mean(x * x, axis=0)
    return num / np.maximum(den, 1e-12)


def covariance_error(y: np.ndarray, mean: np.ndarray) -> float:
    """Normalised Frobenius error of the cross-neuron covariance (flattened windows)."""

    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    yy = y.reshape(-1, y.shape[-1])
    mm = mean.reshape(-1, mean.shape[-1])
    cy = np.atleast_2d(np.cov(yy, rowvar=False).reshape(yy.shape[1], yy.shape[1]))
    cm = np.atleast_2d(np.cov(mm, rowvar=False).reshape(yy.shape[1], yy.shape[1]))
    return float(np.linalg.norm(cy - cm) / max(np.linalg.norm(cy), 1e-12))


def psd_error(y: np.ndarray, mean: np.ndarray) -> float:
    """Mean absolute log-ratio of the PSD (per neuron) over the resolvable band."""

    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    fy = np.abs(np.fft.rfft(y - y.mean(axis=0, keepdims=True), axis=0)) ** 2
    fm = np.abs(np.fft.rfft(mean - mean.mean(axis=0, keepdims=True), axis=0)) ** 2
    py = fy.mean(axis=1)
    pm = fm.mean(axis=1)
    band = slice(1, max(2, py.size // 2))
    ratio = np.log10((py[band] + 1e-12) / (pm[band] + 1e-12))
    return float(np.mean(np.abs(ratio)))


def ensemble_crps(y: np.ndarray, samples: np.ndarray) -> float:
    """CRPS for a sample-based predictive: ``y`` [N, D], ``samples`` [S, N, D].

    The pairwise term uses the sorted identity
    ``mean_{i,j}|x_i - x_j| = 2/S^2 * sum_i (2i - S - 1) x_(i)``, so memory stays
    O(S N D) instead of the O(S^2 N D) of a naive broadcast.
    """

    y = np.asarray(y, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.float64)
    S = samples.shape[0]
    term1 = np.mean(np.abs(samples - y[None]), axis=0)
    ordered = np.sort(samples, axis=0)
    i = np.arange(S, dtype=np.float64).reshape((S,) + (1,) * (samples.ndim - 1))
    term2 = (2.0 / S**2) * np.sum((2.0 * i - S - 1.0) * ordered, axis=0)
    return float(np.mean(term1 - 0.5 * term2))


def ensemble_energy_score(y: np.ndarray, samples: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.float64)
    d1 = np.linalg.norm(samples - y[None], axis=-1).mean(axis=0)
    d2 = np.linalg.norm(samples[:, None] - samples[None, :], axis=-1).mean(axis=(0, 1))
    return float(np.mean(d1 - 0.5 * d2))


def energy_score_gaussian(y: np.ndarray, mean: np.ndarray, std: np.ndarray, *, n_samples: int = 64, seed: int = 0) -> float:
    """Energy score of a diagonal Gaussian, estimated by sampling (secondary metric)."""

    y, mean, sigma = _as3(y, mean, std)
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n_samples,) + mean.shape)
    samples = mean[None] + sigma[None] * eps
    return ensemble_energy_score(y, samples)

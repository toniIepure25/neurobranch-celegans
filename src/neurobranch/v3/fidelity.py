"""Additional dynamical-fidelity metrics for the V3 multi-horizon benchmark.

Everything here is a proper scoring rule or a distributional distance between the observed block and
the simulated ensemble; none of them rewards visual similarity.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "wasserstein1_marginal",
    "mmd_rbf",
    "coherence_error",
    "transition_rate_error",
    "recurrence_error",
    "pit_chi2",
    "lagged_covariance_error",
]


def wasserstein1_marginal(obs: np.ndarray, samples: np.ndarray) -> float:
    """Mean over neurons of the 1-D Wasserstein-1 distance between marginals (quantile form)."""

    pooled = samples.reshape(-1, samples.shape[2])
    qs = np.linspace(0.01, 0.99, 99)
    a = np.quantile(obs, qs, axis=0)
    b = np.quantile(pooled, qs, axis=0)
    return float(np.mean(np.abs(a - b)))


def mmd_rbf(obs: np.ndarray, samples: np.ndarray, *, max_points: int = 200, seed: int = 0) -> float:
    """MMD with an RBF kernel (bandwidth = median pairwise distance) between frame sets."""

    rng = np.random.default_rng(seed)
    pooled = samples.reshape(-1, samples.shape[2])
    take_obs = rng.choice(obs.shape[0], size=min(max_points, obs.shape[0]), replace=False)
    take_sim = rng.choice(pooled.shape[0], size=min(max_points, pooled.shape[0]), replace=False)
    x, y = obs[take_obs], pooled[take_sim]
    both = np.vstack([x, y])
    d2 = np.sum((both[:, None, :] - both[None, :, :]) ** 2, axis=2)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    gamma = 1.0 / max(med, 1e-12)
    k_xx = np.exp(-gamma * np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2))
    k_yy = np.exp(-gamma * np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=2))
    k_xy = np.exp(-gamma * np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2))
    return float(k_xx.mean() + k_yy.mean() - 2 * k_xy.mean())


def coherence_error(obs: np.ndarray, samples: np.ndarray, *, max_pairs: int = 64, seed: int = 0) -> float:
    """Mean absolute difference of magnitude-squared coherence, averaged over a random pair subset."""

    from scipy.signal import coherence

    rng = np.random.default_rng(seed)
    n = obs.shape[1]
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    sim = samples.mean(axis=0)
    nperseg = min(64, obs.shape[0] // 2)
    if nperseg < 8:
        return float("nan")
    _, _ = np.fft.rfftfreq(nperseg, d=1.0), None
    freqs = np.fft.rfftfreq(nperseg, d=1.0)
    band = (freqs > 0.02) & (freqs < 0.4)
    diffs = []
    for a, b in zip(i, j):
        _, ca = coherence(obs[:, a], obs[:, b], fs=1.0, nperseg=nperseg)
        _, cs = coherence(sim[:, a], sim[:, b], fs=1.0, nperseg=nperseg)
        if ca.shape[0] != band.shape[0]:
            band_local = np.zeros(ca.shape[0], dtype=bool)
            band_local[1 : min(ca.shape[0], band.sum() + 1)] = True
            diffs.append(np.mean(np.abs(ca[band_local] - cs[band_local])))
        else:
            diffs.append(np.mean(np.abs(ca[band] - cs[band])))
    return float(np.mean(diffs))


def _events(x: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Count sign changes of the standardised derivative (a crude transition statistic)."""

    d = np.diff(x, axis=0)
    d = d / (d.std(axis=0, keepdims=True) + 1e-9)
    return np.abs(np.diff((d > threshold).astype(np.int8), axis=0)).sum(axis=0) / x.shape[0]


def transition_rate_error(obs: np.ndarray, samples: np.ndarray) -> float:
    rates_obs = _events(obs)
    pooled = samples.mean(axis=0)
    rates_sim = _events(pooled)
    return float(np.mean(np.abs(np.log((rates_sim + 1e-6) / (rates_obs + 1e-6)))))


def recurrence_error(obs: np.ndarray, samples: np.ndarray, *, bins: int = 10) -> float:
    """Compare return-time distributions to the 20th/80th percentile levels (L1 over histogram bins)."""

    def returns(x: np.ndarray) -> np.ndarray:
        out = []
        for q in (0.2, 0.8):
            level = np.quantile(x, q, axis=0)
            above = x > level
            for j in range(x.shape[1]):
                idx = np.flatnonzero(np.diff(above[:, j].astype(np.int8)) == 1)
                if idx.size > 1:
                    out.extend(np.diff(idx).tolist())
        return np.asarray(out) if out else np.array([0.0])

    r_obs, r_sim = returns(obs), returns(samples.mean(axis=0))
    hi = max(np.percentile(r_obs, 95), np.percentile(r_sim, 95), 1.0)
    e_obs, _ = np.histogram(np.clip(r_obs, 0, hi), bins=bins, range=(0, hi), density=True)
    e_sim, _ = np.histogram(np.clip(r_sim, 0, hi), bins=bins, range=(0, hi), density=True)
    width = hi / bins
    return float(np.abs(e_obs - e_sim).sum() * width)


def pit_chi2(obs: np.ndarray, mean: np.ndarray, sd: np.ndarray, *, bins: int = 10) -> float:
    """Chi-square statistic of PIT uniformity for a Gaussian predictive distribution."""

    from scipy.stats import norm

    z = (obs - mean) / np.maximum(sd, 1e-9)
    pits = norm.cdf(z).ravel()
    counts, _ = np.histogram(pits, bins=bins, range=(0, 1))
    expected = pits.size / bins
    return float(((counts - expected) ** 2 / expected).sum())


def lagged_covariance_error(obs: np.ndarray, samples: np.ndarray, *, lag: int = 1) -> float:
    """Relative error of the lag-``lag`` cross-neuron covariance matrix."""

    def lagged(x: np.ndarray) -> np.ndarray:
        a = x[:-lag] - x.mean(axis=0)
        b = x[lag:] - x.mean(axis=0)
        return (a.T @ b) / a.shape[0]

    pooled = samples.mean(axis=0)
    a, b = lagged(obs), lagged(pooled)
    scale = max(np.linalg.norm(a), 1e-9)
    return float(np.linalg.norm(a - b) / scale)

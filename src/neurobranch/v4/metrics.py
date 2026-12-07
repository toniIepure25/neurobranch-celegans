"""Probabilistic scoring rules for V4, with the properties the preflight requires.

Every metric here must pass four gates before use (`tools/metric_validation.py`): an analytical value, a known
ground-truth ranking, degradation under deliberately corrupted input, and refusal to improve when future
information is leaked into the prediction.

Conventions
-----------
`sims` is an array of shape (S, H, N): S sampled trajectories, H frames, N neurons.
`obs` is an array of shape (H, N).
All scores are **lower is better**.
"""

from __future__ import annotations

import numpy as np


def _as_flat(sims: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    S = sims.shape[0]
    return sims.reshape(S, -1), obs.reshape(-1)


def energy_score(sims: np.ndarray, obs: np.ndarray, beta: float = 1.0) -> float:
    """Trajectory energy score ES = E||X - y||^beta - 0.5 E||X - X'||^beta, beta in (0, 2)."""
    flat, o = _as_flat(sims, obs)
    d1 = np.linalg.norm(flat - o[None, :], axis=1) ** beta
    gram = flat @ flat.T
    sq = np.diag(gram)
    dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * gram, 0.0)
    d2 = dist2 ** (beta / 2.0)
    return float(d1.mean() - 0.5 * d2.mean())


def variogram_score(sims: np.ndarray, obs: np.ndarray, p: float = 0.5) -> float:
    """Variogram score VS = sum_{i<j} (|y_i - y_j|^p - E|X_i - X_j|^p)^2, averaged over frame positions.

    Returns the mean over frame positions and pairs, so the number is comparable across horizons and panels.
    """
    S, H, N = sims.shape
    tot, cnt = 0.0, 0
    for i in range(N):
        for j in range(i + 1, N):
            g_obs = np.abs(obs[:, i] - obs[:, j]) ** p
            g_sim = np.abs(sims[:, :, i] - sims[:, :, j]) ** p
            tot += float(np.mean((g_obs - g_sim.mean(axis=0)) ** 2))
            cnt += 1
    return tot / max(cnt, 1)


def crps_ensemble(sims: np.ndarray, obs: np.ndarray) -> float:
    """Mean CRPS over all frame-neuron pairs, using the sorted-ensemble closed form."""
    S, H, N = sims.shape
    y = obs.reshape(-1)
    x = sims.reshape(S, -1)
    xs = np.sort(x, axis=0)
    w = (2.0 * np.arange(1, S + 1) - S - 1.0)[:, None] / (S * S)
    term1 = np.abs(xs - y[None, :]).mean(axis=0)
    term2 = (w * xs).sum(axis=0)
    return float(np.mean(term1 - term2))


def coverage(sims: np.ndarray, obs: np.ndarray, level: float = 0.9) -> float:
    """Fraction of frame-neuron observations inside the ensemble's central `level` interval."""
    lo = np.quantile(sims, (1.0 - level) / 2.0, axis=0)
    hi = np.quantile(sims, 1.0 - (1.0 - level) / 2.0, axis=0)
    return float(np.mean((obs >= lo) & (obs <= hi)))


def pit_histogram(sims: np.ndarray, obs: np.ndarray, bins: int = 10) -> np.ndarray:
    """Probability integral transform histogram; a calibrated ensemble gives a flat histogram."""
    below = (sims < obs[None, :, :]).mean(axis=0).reshape(-1)
    counts, _ = np.histogram(below, bins=bins, range=(0.0, 1.0))
    return counts / max(counts.sum(), 1)


def acf_error(sims: np.ndarray, obs: np.ndarray, lags: int = 5) -> float:
    """Mean absolute difference between ensemble-mean and observed autocorrelation, over lags and neurons."""
    def acf(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0)
        var = (Xc ** 2).mean(axis=0) + 1e-12
        return np.stack([(Xc[k:] * Xc[: len(Xc) - k]).mean(axis=0) / var for k in range(1, lags + 1)])

    a_obs = acf(obs)
    a_sim = np.mean([acf(s) for s in sims], axis=0)
    return float(np.mean(np.abs(a_sim - a_obs)))


def spectral_error(sims: np.ndarray, obs: np.ndarray, n_fft: int = 128) -> float:
    """Mean absolute difference of log radially-averaged power spectra, in nats."""
    def psd(X: np.ndarray) -> np.ndarray:
        F = np.fft.rfft(X - X.mean(axis=0), n=n_fft, axis=0)
        return np.log10(np.abs(F) ** 2 / n_fft + 1e-12)

    p_obs = psd(obs)
    p_sim = np.mean([psd(s) for s in sims], axis=0)
    return float(np.mean(np.abs(p_sim - p_obs)))

def variogram_score_lagged(sims: np.ndarray, obs: np.ndarray, p: float = 1.0, lag: int = 1) -> float:
    """Variogram score computed on temporal increments of length `lag`.

    Registered as V4's primary dependence metric after the specification search in
    `raw/variogram_spec_search.json`: with `lag = 1` and `p = 1` it separates a wrong-dynamics control from the
    true simulator by a factor 2.10, against 1.08 for the lag-0/p=0.5 form used in V3. The lag-0 form is retained
    as the V3-comparable secondary metric.
    """
    S, H, N = sims.shape
    if lag <= 0:
        return variogram_score(sims, obs, p=p)
    d_obs = np.diff(obs, n=lag, axis=0)
    d_sim = np.diff(sims, n=lag, axis=1)
    tot, cnt = 0.0, 0
    for i in range(N):
        for j in range(i + 1, N):
            g_obs = np.abs(d_obs[:, i] - d_obs[:, j]) ** p
            g_sim = np.abs(d_sim[:, :, i] - d_sim[:, :, j]) ** p
            tot += float(np.mean((g_obs - g_sim.mean(axis=0)) ** 2))
            cnt += 1
    return tot / max(cnt, 1)

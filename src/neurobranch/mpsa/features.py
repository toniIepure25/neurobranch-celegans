"""Feature builders for EEG forecasting and cognitive-state decoding."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .data import BANDS


def _band_vector(segment: np.ndarray, sfreq: float, nperseg: int) -> np.ndarray:
    """Log10 band power for one (n_channels, n_times) segment."""
    f, pxx = welch(segment, fs=sfreq, nperseg=min(nperseg, segment.shape[-1]), axis=-1)
    out = []
    for lo, hi in BANDS.values():
        mask = (f >= lo) & (f < hi)
        out.append(pxx[:, mask].mean(axis=-1))
    return np.log10(np.clip(np.stack(out, axis=1), 1e-30, None)).ravel()


def bandpower_series(signal: np.ndarray, sfreq: float, win: float = 0.25, step: float = 0.25) -> np.ndarray:
    """Sliding-window log band power, shape (n_windows, n_bands * n_channels)."""
    n = int(round(win * sfreq))
    stride = int(round(step * sfreq))
    starts = range(0, signal.shape[1] - n + 1, stride)
    rows = [_band_vector(signal[:, s : s + n], sfreq, nperseg=min(n, 128)) for s in starts]
    return np.stack(rows)


def bandpower_epochs(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """Log band power per epoch, shape (n_epochs, n_bands * n_channels)."""
    return np.stack([_band_vector(e, sfreq, nperseg=min(e.shape[-1], 128)) for e in epochs])


def covariance_epochs(epochs: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    """Regularised per-epoch covariance, shape (n_epochs, ch, ch)."""
    covs = []
    eye = np.eye(epochs.shape[1])
    for e in epochs:
        c = e @ e.T / e.shape[-1]
        c = (1 - shrink) * c + shrink * np.trace(c) / c.shape[0] * eye
        covs.append(c)
    return np.stack(covs)


def tangent_vectors(covs: np.ndarray) -> np.ndarray:
    """Log-Euclidean tangent coordinates at the identity: upper triangle of logm(C)."""
    from scipy.linalg import logm

    idx = np.triu_indices(covs.shape[1])
    return np.stack([logm(c)[idx] for c in covs])


def history_stack(P: np.ndarray, index: np.ndarray, length: int) -> np.ndarray:
    """Stack the ``length`` most recent band-power rows ending at each index.

    ``index`` must be >= length - 1; rows are ordered oldest to newest.
    """
    offsets = np.arange(length - 1, -1, -1)
    return P[index[:, None] - offsets[None, :], :].reshape(len(index), -1)


class Standardizer:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale = np.where(scale > 1e-8, scale, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale


class PCATransform:
    """Randomised PCA fitted on training rows only, with a fixed output dimension.

    A full SVD is prohibitive for stacked contexts (up to ~10k columns).  The
    randomised range finder costs O(n d k) and is deterministic given the seed.
    """

    def __init__(self, n_components: int, seed: int = 0, max_fit_rows: int = 20000) -> None:
        self.k = n_components
        self.seed = seed
        self.max_fit_rows = max_fit_rows
        self.mean: np.ndarray | None = None
        self.basis: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "PCATransform":
        n, d = x.shape
        k = min(self.k, n, d)
        rng = np.random.default_rng(self.seed)
        xs = x
        if n > self.max_fit_rows:
            xs = x[rng.choice(n, self.max_fit_rows, replace=False)]
        self.mean = xs.mean(axis=0)
        xc = xs - self.mean
        oversample = min(10, d - k) if d > k else 0
        omega = rng.normal(size=(d, k + oversample))
        q, _ = np.linalg.qr(xc @ omega)
        # One power iteration sharpens the range estimate.
        q, _ = np.linalg.qr(xc @ (xc.T @ q))
        b = q.T @ xc
        _, _, vt = np.linalg.svd(b, full_matrices=False)
        self.basis = vt[:k].T
        self.mean = self.mean
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) @ self.basis

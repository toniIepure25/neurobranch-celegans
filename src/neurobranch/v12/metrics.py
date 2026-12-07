"""Scoring utilities for V12.  Units are never compared across datasets."""

from __future__ import annotations

import numpy as np


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean squared error over every element of the supplied arrays."""
    return float(np.mean((np.asarray(pred, float) - np.asarray(true, float)) ** 2))


def mse_per_unit(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.mean((np.asarray(pred, float) - np.asarray(true, float)) ** 2, axis=0)


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(true, float))))


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    ss = np.sum((true - pred) ** 2)
    st = np.sum((true - true.mean(axis=0)) ** 2) + 1e-12
    return float(1.0 - ss / st)


def gaussian_nll(pred: np.ndarray, true: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Mean per-frame Gaussian NLL, using a Cholesky solve.

    pred/true [K, m], cov [K, m, m] or [m, m].  A scalar covariance approximation
    is never used for a multivariate score.
    """
    pred = np.asarray(pred, float)
    true = np.asarray(true, float)
    K, m = pred.shape
    out = np.empty(K)
    for k in range(K):
        C = np.asarray(cov[k] if np.ndim(cov) == 3 else cov, float)
        C = 0.5 * (C + C.T) + 1e-10 * np.eye(m)
        L = np.linalg.cholesky(C)
        d = true[k] - pred[k]
        z = np.linalg.solve(L, d)
        out[k] = 0.5 * (m * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(L))) + z @ z)
    return out


def energy_score(samples: np.ndarray, observed: np.ndarray) -> float:
    """Joint energy score for samples [n, m] against one observation [m]."""
    S = np.asarray(samples, float)
    y = np.asarray(observed, float)
    a = np.linalg.norm(S - y, axis=1).mean()
    b = np.linalg.norm(S[:, None, :] - S[None, :, :], axis=2).mean()
    return float(a - 0.5 * b)


def variogram_score(samples: np.ndarray, observed: np.ndarray, p: float = 0.5) -> float:
    """Variogram score across neuron pairs; sensitive to cross-unit structure.

    Accepts [n, m] for one joint vector or [n, H, m] for a rollout; the latter
    averages the per-horizon score.
    """
    S = np.asarray(samples, float)
    y = np.asarray(observed, float)
    if S.ndim == 3:
        return float(np.mean([variogram_score(S[:, h, :], y[h], p) for h in range(S.shape[1])]))
    m = len(y)
    i, j = np.triu_indices(m, 1)
    if len(i) > 2000:
        rng = np.random.default_rng(0)
        pick = rng.choice(len(i), 2000, replace=False)
        i, j = i[pick], j[pick]
    dy = np.abs(y[i] - y[j]) ** p
    ds = np.abs(S[:, i] - S[:, j]) ** p
    return float(np.mean((dy[None, :] - ds) ** 2))


def interval_coverage(samples: np.ndarray, observed: np.ndarray, level: float = 0.90) -> float:
    lo = np.quantile(samples, (1 - level) / 2, axis=0)
    hi = np.quantile(samples, 1 - (1 - level) / 2, axis=0)
    return float(np.mean((observed >= lo) & (observed <= hi)))


def ac1(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    vals = []
    for j in range(x.shape[1]):
        v = x[:, j]
        if np.std(v) < 1e-9:
            continue
        vals.append(np.corrcoef(v[:-1], v[1:])[0, 1])
    return float(np.nanmean(vals))


def psd(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    x = x - x.mean(axis=0, keepdims=True)
    return np.mean(np.abs(np.fft.rfft(x, axis=0)) ** 2, axis=1)


def psd_log_corr(a: np.ndarray, b: np.ndarray) -> float:
    p, q = psd(a), psd(b)
    n = min(len(p), len(q))
    return float(np.corrcoef(np.log1p(p[:n]), np.log1p(q[:n]))[0, 1])


def spectral_concentration(x: np.ndarray, fs: float) -> dict[str, float]:
    """Descriptive spectral summary.  Frequency is Hz only when fs is verified."""
    x = np.asarray(x, float)
    x = x - x.mean(axis=0, keepdims=True)
    n = x.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.mean(np.abs(np.fft.rfft(x, axis=0)) ** 2, axis=1)
    if power.sum() <= 0:
        return {"peak_hz": float("nan"), "concentration": float("nan"), "centroid_hz": float("nan")}
    p = power / power.sum()
    k = int(np.argmax(p))
    return {
        "peak_hz": float(freqs[k]),
        "concentration": float(p[k]),
        "centroid_hz": float(np.sum(freqs * p)),
    }


def bootstrap_mean_ci(values: np.ndarray, draws: int = 5000, seed: int = 20261205) -> dict[str, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0, "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(draws, len(v)))
    b = v[idx].mean(axis=1)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "low": float(np.quantile(b, 0.025)),
        "high": float(np.quantile(b, 0.975)),
    }


def paired_log_ratio(model_mse: np.ndarray, base_mse: np.ndarray) -> dict[str, object]:
    """Per-recording log MSE ratio and a recording-level bootstrap CI."""
    m = np.asarray(model_mse, float)
    b = np.asarray(base_mse, float)
    ok = (m > 0) & (b > 0)
    lr = np.log(m[ok] / b[ok])
    ci = bootstrap_mean_ci(lr)
    return {
        "n": int(ok.sum()),
        "mean_log_ratio": float(np.mean(lr)) if len(lr) else float("nan"),
        "geometric_ratio": float(np.exp(np.mean(lr))) if len(lr) else float("nan"),
        "median_ratio": float(np.exp(np.median(lr))) if len(lr) else float("nan"),
        "ci_low_ratio": float(np.exp(ci["low"])),
        "ci_high_ratio": float(np.exp(ci["high"])),
        "fraction_improved": float(np.mean(lr < 0)) if len(lr) else float("nan"),
    }


def stable_cov(X: np.ndarray, lam: float = 0.1, floor: float = 1e-8) -> np.ndarray:
    S = np.cov(np.asarray(X, float).T)
    if np.ndim(S) == 0:
        S = np.array([[float(S)]])
    S = (1 - lam) * S + lam * np.diag(np.diag(S))
    S = 0.5 * (S + S.T)
    ev, V = np.linalg.eigh(S)
    return V @ np.diag(np.maximum(ev, floor)) @ V.T


def spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))

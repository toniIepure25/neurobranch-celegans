"""Forecast metrics and calibration checks for HSD rollouts."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from scipy.special import ndtr

from .model import HSDModel
from .simulate import branch

__all__ = [
    "r2_per_horizon",
    "mse_per_horizon",
    "crps_gaussian",
    "crps_samples",
    "energy_score",
    "interval_coverage",
    "evaluate_model",
]


def _as_horizon_array(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"{name} must have shape [S, H, N] or [H, N], got {arr.shape}")
    return arr


def r2_per_horizon(
    predictions: np.ndarray,
    targets: np.ndarray,
    horizons: Iterable[int] | None = None,
) -> dict[int, float]:
    """Coefficient of determination at each requested horizon.

    The score is computed over all forecast origins and neurons at that
    horizon.  A perfect constant prediction gives the usual undefined value
    when the target variance is zero; that case is returned as ``nan``.
    """
    pred = _as_horizon_array(predictions, "predictions")
    true = _as_horizon_array(targets, "targets")
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {true.shape}")
    if horizons is None:
        horizons = range(1, pred.shape[1] + 1)
    out: dict[int, float] = {}
    for horizon in horizons:
        idx = int(horizon) - 1
        if idx < 0 or idx >= pred.shape[1]:
            raise ValueError(f"horizon {horizon} is outside the forecast array")
        p = pred[:, idx, :].reshape(-1)
        t = true[:, idx, :].reshape(-1)
        ss_res = float(np.sum((p - t) ** 2))
        ss_tot = float(np.sum((t - t.mean()) ** 2))
        out[int(horizon)] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return out


def mse_per_horizon(
    predictions: np.ndarray,
    targets: np.ndarray,
    horizons: Iterable[int] | None = None,
) -> dict[int, float]:
    pred = _as_horizon_array(predictions, "predictions")
    true = _as_horizon_array(targets, "targets")
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {true.shape}")
    if horizons is None:
        horizons = range(1, pred.shape[1] + 1)
    out: dict[int, float] = {}
    for horizon in horizons:
        idx = int(horizon) - 1
        if idx < 0 or idx >= pred.shape[1]:
            raise ValueError(f"horizon {horizon} is outside the forecast array")
        out[int(horizon)] = float(np.mean((pred[:, idx] - true[:, idx]) ** 2))
    return out


def crps_gaussian(mean: np.ndarray, std: np.ndarray, observation: np.ndarray) -> np.ndarray:
    """Elementwise continuous ranked probability score for ``N(mean, std^2)``.

    Uses the closed form
    ``sigma * (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))``.
    """
    mu = np.asarray(mean, dtype=np.float64)
    sigma = np.maximum(np.asarray(std, dtype=np.float64), 1e-12)
    obs = np.asarray(observation, dtype=np.float64)
    if not (mu.shape == sigma.shape == obs.shape):
        raise ValueError("mean, std and observation must have the same shape")
    z = (obs - mu) / sigma
    cdf = ndtr(z)
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))


def crps_samples(samples: np.ndarray, observation: np.ndarray) -> float:
    """Empirical CRPS from predictive samples.

    ``samples`` has shape ``[..., M, D]`` or ``[M]`` and ``observation`` has the
    corresponding shape without ``M``.
    """
    sample = np.asarray(samples, dtype=np.float64)
    obs = np.asarray(observation, dtype=np.float64)
    if sample.ndim < 1:
        raise ValueError("samples must have at least one dimension")
    if sample.ndim == 1:
        if obs.ndim != 0:
            raise ValueError("1-D samples require a scalar observation")
        m = sample.shape[0]
        term1 = np.abs(sample - obs)
        pair = np.abs(sample[:, None] - sample[None, :])
        return float(np.mean(term1)) - 0.5 * float(np.mean(pair))
    m = sample.shape[-2]
    if sample.shape[:-2] != obs.shape:
        # Allow [M, D] samples against [D] observations; broadcasting handles
        # the empty leading shape in the term below.
        if not (sample.ndim == 2 and sample.shape[-1] == obs.shape[-1]):
            raise ValueError(f"cannot align samples {sample.shape} with observation {obs.shape}")
    term1 = np.abs(sample - np.expand_dims(obs, axis=-2))
    term1_mean = float(np.mean(term1))
    flat = sample.reshape(-1, m)
    # Mean pairwise distance per leading element, then average.
    term2 = 0.5 * float(np.mean(np.abs(flat[:, :, None] - flat[:, None, :])))
    return term1_mean - term2


def energy_score(samples: np.ndarray, observation: np.ndarray) -> float:
    """Multivariate energy score averaged over leading observations.

    ``samples`` is ``[..., M, D]`` and ``observation`` is ``[..., D]``.
    """
    sample = np.asarray(samples, dtype=np.float64)
    obs = np.asarray(observation, dtype=np.float64)
    if sample.ndim < 2 or sample.shape[-2] < 1:
        raise ValueError("samples must have shape [..., M, D] with M >= 1")
    expected = sample.shape[:-2] + (sample.shape[-1],)
    if obs.shape != expected:
        raise ValueError(f"cannot align samples {sample.shape} with observation {obs.shape}")
    diff = sample - np.expand_dims(obs, axis=-2)
    term1 = np.linalg.norm(diff, axis=-1).mean(axis=-1)
    pairwise = sample[..., :, None, :] - sample[..., None, :, :]
    term2 = 0.5 * np.linalg.norm(pairwise, axis=-1).mean(axis=(-2, -1))
    return float(np.mean(term1 - term2))


def interval_coverage(samples: np.ndarray, observation: np.ndarray, level: float) -> float:
    """Empirical coverage of equal-tailed central intervals from samples."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    sample = np.asarray(samples, dtype=np.float64)
    obs = np.asarray(observation, dtype=np.float64)
    if sample.ndim < 2:
        raise ValueError("samples must have shape [..., M, D]")
    expected = sample.shape[:-2] + (sample.shape[-1],)
    if obs.shape != expected:
        raise ValueError(f"cannot align samples {sample.shape} with observation {obs.shape}")
    alpha = 0.5 * (1.0 - level)
    lower = np.quantile(sample, alpha, axis=-2)
    upper = np.quantile(sample, 1.0 - alpha, axis=-2)
    return float(np.mean((obs >= lower) & (obs <= upper)))


def _extract_y(data: Any) -> np.ndarray:
    if isinstance(data, dict):
        y = data.get("y")
        if y is None:
            raise KeyError("data mapping must contain 'y'")
        return np.asarray(y, dtype=np.float64)
    return np.asarray(data, dtype=np.float64)


def evaluate_model(
    model: HSDModel,
    data: Any,
    starts: Iterable[int],
    *,
    horizons: tuple[int, ...] = (1, 5, 10),
    n_samples: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate free-running forecast distributions from multiple origins.

    Every origin uses only observations up to that index.  R^2 and MSE use the
    ensemble mean; CRPS, energy score and coverage use the sampled predictive
    distribution.  Targets are the observed calcium traces.
    """
    y = _extract_y(data)
    if y.ndim != 2:
        raise ValueError("evaluate_model currently expects a single [T, N] sequence")
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    starts = [int(s) for s in starts]
    if not starts:
        raise ValueError("at least one start is required")
    max_h = max(int(h) for h in horizons)
    if max_h < 1:
        raise ValueError("horizons must be >= 1")
    for start in starts:
        if start < 0 or start + max_h >= y.shape[0]:
            raise ValueError(f"start {start} does not leave room for horizon {max_h}")

    sample_rows: list[np.ndarray] = []
    truth_rows: list[np.ndarray] = []
    for start in starts:
        result = branch(
            model,
            y,
            start,
            max_h,
            n_branches=n_samples,
            seed=seed + 1009 * start,
        )
        sample_rows.append(np.asarray(result["y"], dtype=np.float64))
        truth_rows.append(y[start + 1 : start + 1 + max_h])
    samples = np.stack(sample_rows, axis=0)  # [S, M, H, N]
    truth = np.stack(truth_rows, axis=0)  # [S, H, N]

    means = samples.mean(axis=1)
    stds = samples.std(axis=1, ddof=0)
    horizons = tuple(int(h) for h in horizons)
    r2_all = r2_per_horizon(means, truth, horizons)
    mse_all = mse_per_horizon(means, truth, horizons)
    crps: dict[int, float] = {}
    energy: dict[int, float] = {}
    coverage_50: dict[int, float] = {}
    coverage_90: dict[int, float] = {}
    for horizon in horizons:
        idx = horizon - 1
        crps[horizon] = float(np.mean(crps_gaussian(means[:, idx], stds[:, idx], truth[:, idx])))
        energy[horizon] = energy_score(samples[:, :, idx, :], truth[:, idx])
        coverage_50[horizon] = interval_coverage(samples[:, :, idx, :], truth[:, idx], 0.50)
        coverage_90[horizon] = interval_coverage(samples[:, :, idx, :], truth[:, idx], 0.90)

    return {
        "r2": {str(k): float(v) for k, v in r2_all.items()},
        "mse": {str(k): float(v) for k, v in mse_all.items()},
        "crps": {str(k): float(v) for k, v in crps.items()},
        "energy_score": {str(k): float(v) for k, v in energy.items()},
        "coverage": {
            "50": {str(k): float(v) for k, v in coverage_50.items()},
            "90": {str(k): float(v) for k, v in coverage_90.items()},
        },
        "n_starts": len(starts),
        "n_samples": int(n_samples),
        "horizons": list(horizons),
    }

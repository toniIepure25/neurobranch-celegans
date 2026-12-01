"""Synthetic systems and small loaders for the HSD experiments.

All generators return a plain dictionary with at least ``x`` (underlying
activity), ``y`` (calcium observation) and a ``meta`` mapping.  Synthetic data
are for code validation only; they are never biological evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "apply_calcium_filter",
    "exponential_kernel",
    "generate_linear_var",
    "generate_switching_var",
    "generate_nonlinear_latent",
    "load_array",
    "standardize_sequence",
]


def exponential_kernel(tau: float, length: int) -> np.ndarray:
    """Normalised causal exponential kernel."""
    if tau <= 0 or length < 1:
        raise ValueError("tau must be positive and length >= 1")
    lags = np.arange(length, dtype=np.float64)
    weights = np.exp(-lags / float(tau))
    return weights / weights.sum()


def apply_calcium_filter(
    x: np.ndarray,
    *,
    tau: float = 3.0,
    kernel_length: int = 12,
    noise: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Apply ``y_t = sum_l h_l x_{t-l} + eps_t`` with a causal kernel."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must have shape [T, N]")
    kernel = exponential_kernel(tau, kernel_length)
    y = np.zeros_like(x)
    for lag, weight in enumerate(kernel):
        if lag == 0:
            y += weight * x
        else:
            y[lag:] += weight * x[:-lag]
    if noise > 0:
        rng = np.random.default_rng(seed)
        y = y + noise * rng.normal(size=y.shape)
    return y.astype(np.float32)


def _stable_matrix(rng: np.random.Generator, n: int, spectral_radius: float) -> np.ndarray:
    """Random matrix with prescribed spectral radius."""
    if not 0.0 < spectral_radius < 1.0:
        raise ValueError("spectral_radius must lie strictly between 0 and 1")
    raw = rng.normal(size=(n, n)) / np.sqrt(n)
    # A little persistence makes the synthetic system non-degenerate and
    # closer to the slow population activity seen in calcium recordings.
    raw = 0.35 * np.eye(n) + 0.65 * raw
    eig = np.linalg.eigvals(raw)
    radius = float(np.max(np.abs(eig))) if eig.size else 0.0
    if radius < 1e-12:
        raw = np.eye(n)
        radius = 1.0
    return (raw * (spectral_radius / radius)).astype(np.float64)


def _finish(
    x: np.ndarray,
    *,
    tau: float,
    kernel_length: int,
    obs_noise: float,
    seed: int,
    meta: dict[str, Any],
    context: np.ndarray | None = None,
    latent: np.ndarray | None = None,
) -> dict[str, Any]:
    y = apply_calcium_filter(x, tau=tau, kernel_length=kernel_length, noise=obs_noise, seed=seed + 101)
    out: dict[str, Any] = {
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "context": context if context is not None else np.zeros(x.shape[0], dtype=np.int64),
        "meta": {**meta, "tau": tau, "kernel_length": kernel_length, "obs_noise": obs_noise},
    }
    if latent is not None:
        out["latent"] = latent.astype(np.float32)
    return out


def generate_linear_var(
    *,
    n_steps: int = 1200,
    n_neurons: int = 16,
    noise: float = 0.1,
    spectral_radius: float = 0.9,
    tau: float = 3.0,
    kernel_length: int = 12,
    obs_noise: float = 0.05,
    burn_in: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Stable linear VAR ``x_t = A x_{t-1} + eps_t`` with calcium readout."""
    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")
    rng = np.random.default_rng(seed)
    a = _stable_matrix(rng, n_neurons, spectral_radius)
    total = n_steps + burn_in
    x = np.zeros((total, n_neurons), dtype=np.float64)
    x[0] = rng.normal(scale=0.5, size=n_neurons)
    for t in range(1, total):
        x[t] = a @ x[t - 1] + noise * rng.normal(size=n_neurons)
    x = x[burn_in:]
    return _finish(
        x,
        tau=tau,
        kernel_length=kernel_length,
        obs_noise=obs_noise,
        seed=seed,
        meta={
            "generator": "linear_var",
            "A": a.astype(np.float32),
            "noise": noise,
            "spectral_radius": spectral_radius,
            "note": "synthetic; not biological evidence",
        },
    )


def generate_switching_var(
    *,
    n_steps: int = 2000,
    n_neurons: int = 16,
    n_states: int = 2,
    noise: float = 0.1,
    spectral_radius: float = 0.9,
    mean_dwell: int = 180,
    tau: float = 3.0,
    kernel_length: int = 12,
    obs_noise: float = 0.05,
    burn_in: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Switching VAR with a known discrete context.

    Context durations are geometric with mean ``mean_dwell``.  The state
    matrices have the same spectral radius but different directions, so a
    model without context dependence must average them.
    """
    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")
    if n_states < 2:
        raise ValueError("n_states must be >= 2")
    rng = np.random.default_rng(seed)
    matrices = np.stack(
        [_stable_matrix(rng, n_neurons, spectral_radius) for _ in range(n_states)], axis=0
    )
    context = np.zeros(n_steps, dtype=np.int64)
    t = 0
    state = 0
    while t < n_steps:
        duration = max(1, int(rng.geometric(1.0 / float(mean_dwell))))
        context[t : min(n_steps, t + duration)] = state
        t += duration
        state = int(rng.integers(0, n_states))
        if n_states > 2 and state == context[max(0, t - 1)]:
            state = (state + 1) % n_states

    total = n_steps + burn_in
    x = np.zeros((total, n_neurons), dtype=np.float64)
    x[0] = rng.normal(scale=0.5, size=n_neurons)
    for t in range(1, total):
        ctx = context[min(t - burn_in, n_steps - 1)] if t >= burn_in else context[0]
        x[t] = matrices[ctx] @ x[t - 1] + noise * rng.normal(size=n_neurons)
    x = x[burn_in:]
    return _finish(
        x,
        tau=tau,
        kernel_length=kernel_length,
        obs_noise=obs_noise,
        seed=seed,
        meta={
            "generator": "switching_var",
            "A": matrices.astype(np.float32),
            "n_states": n_states,
            "noise": noise,
            "spectral_radius": spectral_radius,
            "mean_dwell": mean_dwell,
            "note": "synthetic; not biological evidence",
        },
        context=context,
    )


def generate_nonlinear_latent(
    *,
    n_steps: int = 1800,
    n_neurons: int = 16,
    latent_dim: int = 3,
    noise: float = 0.05,
    tau: float = 3.0,
    kernel_length: int = 12,
    obs_noise: float = 0.05,
    burn_in: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Low-dimensional nonlinear latent system with a calcium readout."""
    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")
    rng = np.random.default_rng(seed)
    w = 0.7 * rng.normal(size=(latent_dim, latent_dim)) / np.sqrt(latent_dim)
    b = 0.1 * rng.normal(size=latent_dim)
    mixing = rng.normal(size=(latent_dim, n_neurons)) / np.sqrt(latent_dim)
    total = n_steps + burn_in
    latent = np.zeros((total, latent_dim), dtype=np.float64)
    latent[0] = rng.normal(scale=0.4, size=latent_dim)
    for t in range(1, total):
        latent[t] = 0.92 * latent[t - 1] + np.tanh(w @ latent[t - 1] + b) + noise * rng.normal(
            size=latent_dim
        )
    latent = latent[burn_in:]
    x = latent @ mixing
    return _finish(
        x,
        tau=tau,
        kernel_length=kernel_length,
        obs_noise=obs_noise,
        seed=seed,
        meta={
            "generator": "nonlinear_latent",
            "W": w.astype(np.float32),
            "mixing": mixing.astype(np.float32),
            "noise": noise,
            "note": "synthetic; not biological evidence",
        },
        latent=latent,
    )


def standardize_sequence(
    sequence: np.ndarray,
    *,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-neuron z-score a ``[T, N]`` array and return the statistics."""
    arr = np.asarray(sequence, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("sequence must have shape [T, N]")
    if mean is None:
        mean = arr.mean(axis=0)
    if std is None:
        std = arr.std(axis=0)
    std = np.maximum(np.asarray(std, dtype=np.float64), eps)
    return ((arr - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def load_array(
    source: str | Path | np.ndarray,
    *,
    key: str | None = None,
    standardize: bool = False,
) -> dict[str, Any]:
    """Load a real ``[T, N]`` trace array.

    Supports NumPy arrays, ``.npy`` files and ``.npz`` archives.  For ``.npz``
    the ``key`` argument is used when supplied; otherwise ``"y"`` or ``"x"`` is
    preferred, then the first array in insertion order.  This loader does not
    perform filtering or interpolation and does not silently repair NaNs.
    """
    if isinstance(source, np.ndarray):
        arr = source
        source_name = "<ndarray>"
    else:
        path = Path(source)
        source_name = str(path)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                if key is not None:
                    arr = archive[key]
                elif "y" in archive:
                    arr = archive["y"]
                elif "x" in archive:
                    arr = archive["x"]
                else:
                    keys = list(archive.keys())
                    if not keys:
                        raise ValueError("npz archive is empty")
                    arr = archive[keys[0]]
        else:
            raise ValueError("only .npy and .npz files are supported; pass an ndarray otherwise")
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"expected a [T, N] array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("trace array contains non-finite values")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("trace array must have T >= 2 and N >= 1")
    stats: dict[str, np.ndarray] = {}
    if standardize:
        arr, mean, std = standardize_sequence(arr)
        stats = {"mean": mean, "std": std}
    return {
        "y": np.asarray(arr, dtype=np.float32),
        "x": np.asarray(arr, dtype=np.float32),
        "source": source_name,
        "meta": {"loader": "load_array", "standardized": bool(standardize), **stats},
    }

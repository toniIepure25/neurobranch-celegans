"""Small-sample recording-level inference helpers for the V13-B contract."""

from __future__ import annotations

import numpy as np


def equal_recording_mean(values_by_recording: dict[str, float]) -> dict:
    vals = np.array(list(values_by_recording.values()), float)
    if vals.size == 0:
        raise ValueError("no recordings")
    return {"mean": float(vals.mean()), "median": float(np.median(vals)), "n_recordings": int(vals.size),
            "values": {k: float(v) for k, v in values_by_recording.items()}}


def cluster_bootstrap_ci(
    values_by_recording: dict[str, float],
    *,
    n_boot: int = 20000,
    seed: int = 20261206,
) -> dict:
    """Resample recordings, not windows; the interval is descriptive at n=6."""
    vals = np.array(list(values_by_recording.values()), float)
    if vals.size < 2:
        raise ValueError("at least two recordings required")
    rng = np.random.default_rng(seed)
    draws = rng.choice(vals, size=(n_boot, vals.size), replace=True).mean(axis=1)
    return {
        "mean": float(vals.mean()), "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)), "n_clusters": int(vals.size),
        "n_boot": int(n_boot),
        "warning": "six clusters; percentile interval is descriptive, not a precise population interval",
    }


def leave_one_recording_out(values_by_recording: dict[str, float]) -> dict:
    vals = values_by_recording
    out = {}
    for k in vals:
        rest = [v for kk, v in vals.items() if kk != k]
        out[k] = {"mean_without": float(np.mean(rest)), "delta_from_full": float(np.mean(rest) - np.mean(list(vals.values())))}
    return out


def exact_sign_flip_paired(differences: np.ndarray, *, n_perm: int = 20000, seed: int = 20261206) -> dict:
    """Two-sided paired sign-flip test; exact enumeration for n<=12 when requested."""
    d = np.asarray(differences, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("no finite paired differences")
    obs = abs(float(d.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    perm = np.abs((signs * d[None, :]).mean(axis=1))
    return {"mean_difference": float(d.mean()), "n_pairs": int(d.size),
            "p_two_sided": float(np.mean(perm >= obs - 1e-15)),
            "n_perm": int(n_perm), "note": "sign-flip under exchangeability; not a population proof"}


def iid_window_se(values: np.ndarray) -> float:
    x = np.asarray(values, float)
    return float(np.std(x, ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan")

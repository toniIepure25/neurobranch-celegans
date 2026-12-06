"""Final V13-B scoring and calibration primitives (independent of production metrics).

All vectorised scores operate on complete trajectories shaped ``[M, H, N]``.
No function here resamples horizons independently: a call receives a complete
trajectory sample array, and flattening order is ``time-major`` (``H*N``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import ks_1samp, norm


class MetricDefinitionError(ValueError):
    """Raised when a metric is asked to evaluate an incompatible object."""


# ---------------------------------------------------------------------------
# Energy scores
# ---------------------------------------------------------------------------


def _as_samples(samples: np.ndarray, dim: int | None = None) -> np.ndarray:
    S = np.asarray(samples, float)
    if S.ndim < 2:
        raise MetricDefinitionError("samples must have at least [M, d] dimensions")
    if dim is not None and S.shape[-1] != dim:
        raise MetricDefinitionError(f"expected last dimension {dim}, got {S.shape[-1]}")
    if S.shape[0] < 1:
        raise MetricDefinitionError("samples must contain at least one member")
    if not np.isfinite(S).all():
        raise MetricDefinitionError("samples contain non-finite values")
    return S


def energy_score_empirical(samples: np.ndarray, observed: np.ndarray) -> float:
    """Energy Score of the empirical ensemble distribution, self-pairs included.

    ES_V = mean_i ||X_i-y|| - 1/(2 M^2) sum_ij ||X_i-X_j||.
    """
    S = _as_samples(samples)
    y = np.asarray(observed, float).reshape(-1)
    if S.reshape(S.shape[0], -1).shape[1] != y.size:
        raise MetricDefinitionError("sample and observation dimensions differ")
    S = S.reshape(S.shape[0], -1)
    M = S.shape[0]
    a = np.linalg.norm(S - y[None, :], axis=1).mean()
    diff = S[:, None, :] - S[None, :, :]
    b = np.linalg.norm(diff, axis=2).mean()
    return float(a - 0.5 * b)


def energy_score_fair(samples: np.ndarray, observed: np.ndarray) -> float:
    """Fair (U-statistic) ensemble Energy Score, self-pairs excluded.

    ES_U = mean_i ||X_i-y|| - 1/(2 M (M-1)) sum_{i != j} ||X_i-X_j||.
    Requires M >= 2.  May be negative; do not clip.
    """
    S = _as_samples(samples)
    y = np.asarray(observed, float).reshape(-1)
    S = S.reshape(S.shape[0], -1)
    if S.shape[1] != y.size:
        raise MetricDefinitionError("sample and observation dimensions differ")
    M = S.shape[0]
    if M < 2:
        raise MetricDefinitionError("fair Energy Score requires M >= 2")
    a = np.linalg.norm(S - y[None, :], axis=1).mean()
    diff = S[:, None, :] - S[None, :, :]
    d = np.linalg.norm(diff, axis=2)
    b = (d.sum() - np.trace(d)) / (M * (M - 1))
    return float(a - 0.5 * b)


def joint_trajectory_energy(
    samples: np.ndarray,
    observed: np.ndarray,
    *,
    estimator: str = "fair",
) -> float:
    """Energy score of a complete H x N trajectory, time-major flattening.

    ``samples`` must be ``[M,H,N]`` from one predictive law; independent horizon
    resampling is forbidden by the shape contract.
    """
    S = _as_samples(samples)
    y = np.asarray(observed, float)
    if S.ndim != 3 or y.ndim != 2 or S.shape[1:] != y.shape:
        raise MetricDefinitionError("joint trajectory requires samples [M,H,N] and observed [H,N]")
    if estimator == "empirical":
        return energy_score_empirical(S, y)
    if estimator == "fair":
        return energy_score_fair(S, y)
    raise MetricDefinitionError(f"unknown Energy estimator: {estimator}")


# ---------------------------------------------------------------------------
# Variogram pair sets and scores
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariogramPairs:
    """Explicit pair set over a flattened time-major trajectory."""

    left: np.ndarray
    right: np.ndarray
    kind: str
    names: tuple[str, str]

    def __post_init__(self) -> None:
        if self.left.shape != self.right.shape:
            raise MetricDefinitionError("pair index arrays must have equal length")
        if self.left.size == 0:
            raise MetricDefinitionError("pair set is empty")

    @property
    def size(self) -> int:
        return int(self.left.size)


def variogram_pairs(
    horizon: int,
    neurons: int,
    kind: str,
    *,
    max_pairs: int | None = 4000,
    seed: int = 0,
) -> VariogramPairs:
    """Build temporal, spatial or spatiotemporal pairs.

    - ``temporal``: same neuron, different times.
    - ``spatial``: different neurons, same time.
    - ``spatiotemporal``: different neurons, different times.
    Pair weights are uniform; pair subsampling is deterministic given ``seed``.
    """
    H, N = int(horizon), int(neurons)
    if H < 2 or N < 1:
        raise MetricDefinitionError("need H>=2 and N>=1")
    if kind == "temporal":
        pairs = [(t1 * N + n, t2 * N + n) for n in range(N) for t1 in range(H) for t2 in range(t1 + 1, H)]
        names = ("earlier", "later")
    elif kind == "spatial":
        if N < 2:
            raise MetricDefinitionError("spatial variogram requires N>=2")
        pairs = [(t * N + a, t * N + b) for t in range(H) for a, b in combinations(range(N), 2)]
        names = ("neuron_a", "neuron_b")
    elif kind == "spatiotemporal":
        if N < 2 or H < 2:
            raise MetricDefinitionError("spatiotemporal variogram requires N>=2 and H>=2")
        pairs = [
            (t1 * N + a, t2 * N + b)
            for t1 in range(H)
            for t2 in range(H)
            for a, b in combinations(range(N), 2)
            if t1 != t2
        ]
        names = ("time_neuron_a", "time_neuron_b")
    else:
        raise MetricDefinitionError(f"unknown variogram kind: {kind}")
    left = np.array([p[0] for p in pairs], dtype=np.int64)
    right = np.array([p[1] for p in pairs], dtype=np.int64)
    if max_pairs is not None and left.size > max_pairs:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(left.size, size=max_pairs, replace=False))
        left, right = left[idx], right[idx]
    return VariogramPairs(left=left, right=right, kind=kind, names=names)


def _flat(samples: np.ndarray, observed: np.ndarray, dim: int):
    S = _as_samples(samples).reshape(np.asarray(samples).shape[0], -1)
    y = np.asarray(observed, float).reshape(-1)
    if S.shape[1] != dim or y.size != dim:
        raise MetricDefinitionError("flattened dimension mismatch")
    return S, y


def variogram_score_empirical(
    samples: np.ndarray,
    observed: np.ndarray,
    pairs: VariogramPairs,
    *,
    p: float = 0.5,
    weights: np.ndarray | None = None,
) -> float:
    """Plug-in variogram score with the empirical ensemble expectation.

    VS = sum_pairs w * (|y_i-y_j|^p - mean_m |X_mi-X_mj|^p)^2.
    The plug-in expected increment is upward-biased by finite M; see
    ``variogram_score_crossfit``.
    """
    S0 = _as_samples(samples)
    dim = int(np.prod(S0.shape[1:]))
    S, y = _flat(samples, observed, dim)
    if p <= 0:
        raise MetricDefinitionError("p must be positive")
    dy = np.abs(y[pairs.left] - y[pairs.right]) ** p
    ds = np.abs(S[:, pairs.left] - S[:, pairs.right]) ** p
    model = ds.mean(axis=0)
    w = np.ones_like(dy) if weights is None else np.asarray(weights, float)
    if w.shape != dy.shape:
        raise MetricDefinitionError("weights shape mismatch")
    w = w / w.sum()
    return float(np.sum(w * (dy - model) ** 2))


def variogram_score_crossfit(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    observed: np.ndarray,
    pairs: VariogramPairs,
    *,
    p: float = 0.5,
) -> float:
    """Two-group cross-fit expectation, reducing finite-ensemble plug-in bias.

    The expected increment for group A is estimated from independent group B and
    vice versa.  This is a labelled fair-ish estimator, not the empirical score.
    """
    A0 = _as_samples(samples_a)
    dim = int(np.prod(A0.shape[1:]))
    A, y = _flat(samples_a, observed, dim)
    B, y2 = _flat(samples_b, observed, dim)
    if not np.array_equal(y, y2):
        raise MetricDefinitionError("observations differ between groups")
    dy = np.abs(y[pairs.left] - y[pairs.right]) ** p
    ea = np.abs(A[:, pairs.left] - A[:, pairs.right]) ** p
    eb = np.abs(B[:, pairs.left] - B[:, pairs.right]) ** p
    # Cross-fit: A's residual uses B's expectation, B's uses A's.
    return float(0.5 * np.mean((dy - eb.mean(0)) ** 2) + 0.5 * np.mean((dy - ea.mean(0)) ** 2))


def variogram_score(
    samples: np.ndarray,
    observed: np.ndarray,
    *,
    kind: str = "spatial",
    p: float = 0.5,
    max_pairs: int | None = 4000,
) -> float:
    S = _as_samples(samples)
    if S.ndim != 3:
        raise MetricDefinitionError("samples must be [M,H,N]")
    pairs = variogram_pairs(S.shape[1], S.shape[2], kind, max_pairs=max_pairs)
    return variogram_score_empirical(S, observed, pairs, p=p)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def pit_values(observed: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """PIT for a Gaussian predictive CDF using absolute observations."""
    y = np.asarray(observed, float)
    m = np.asarray(mean, float)
    s = np.asarray(sd, float)
    if y.shape != m.shape or y.shape != s.shape:
        raise MetricDefinitionError("observed/mean/sd shapes differ")
    if np.any(s <= 0):
        raise MetricDefinitionError("predictive sd must be positive")
    return norm.cdf((y - m) / s)


def randomized_pit_empirical(observed: np.ndarray, samples: np.ndarray, seed: int = 0) -> np.ndarray:
    """Randomized PIT for an empirical predictive sample.

    ``samples`` is [M, ...] and ``observed`` broadcasts over trailing dims.
    Ties receive a uniform jitter; this is a rank-based diagnostic.
    """
    S = np.asarray(samples, float)
    y = np.asarray(observed, float)
    if S.shape[1:] != y.shape:
        raise MetricDefinitionError("sample trailing shape must equal observed shape")
    below = (S < y[None, ...]).mean(axis=0)
    equal = (S == y[None, ...]).mean(axis=0)
    rng = np.random.default_rng(seed)
    return below + rng.random(y.shape) * equal


def pit_summary(pit: np.ndarray) -> dict:
    u = np.asarray(pit, float).reshape(-1)
    if u.size == 0 or np.any(~np.isfinite(u)):
        raise MetricDefinitionError("PIT values must be finite and non-empty")
    # Under a correctly specified continuous predictive distribution, PIT values
    # are Uniform(0,1).  The null CDF is therefore the identity, NOT norm.cdf.
    # (Passing norm.cdf here yields a spurious ~0.5 statistic and was a V13-A defect.)
    ks = ks_1samp(u, lambda x: np.asarray(x, float))
    return {
        "n": int(u.size),
        "mean": float(u.mean()),
        "median": float(np.median(u)),
        "fraction_below_0.05": float(np.mean(u < 0.05)),
        "fraction_above_0.95": float(np.mean(u > 0.95)),
        "ks_statistic": float(ks.statistic),
        "ks_p_value_descriptive_only": float(ks.pvalue),
        "null_cdf": "uniform(0,1)",
        "note": "Dependent overlapping windows invalidate the IID KS p-value; use the statistic as an effect size.",
    }


def quantile_calibration(observed: np.ndarray, mean: np.ndarray, sd: np.ndarray, levels: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) -> list[dict]:
    y = np.asarray(observed, float).reshape(-1)
    m = np.asarray(mean, float).reshape(-1)
    s = np.asarray(sd, float).reshape(-1)
    out = []
    for q in levels:
        z = norm.ppf(q)
        out.append({"nominal": float(q), "empirical": float(np.mean(y <= m + z * s))})
    return out


def interval_width(mean: np.ndarray, sd: np.ndarray, level: float = 0.90) -> float:
    s = np.asarray(sd, float)
    if np.any(s < 0):
        raise MetricDefinitionError("sd must be non-negative")
    return float(2 * norm.ppf(0.5 + level / 2) * np.mean(s))


# ---------------------------------------------------------------------------
# Temporal variance contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalWindow:
    recording: str
    origin: int
    horizon: int
    neuron: int
    variance: float
    n_time: int
    n_members: int
    estimand: str = "within_trajectory_temporal_variance"
    ddof: int = 1


def within_trajectory_variance(
    x: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """Per-trajectory/per-neuron temporal variance, time-major [M,H,N]."""
    S = _as_samples(x)
    if S.ndim != 3:
        raise MetricDefinitionError("expected [M,H,N]")
    if ddof < 0:
        raise MetricDefinitionError("ddof must be non-negative")
    if mask is not None:
        M = np.asarray(mask, bool)
        if M.shape != S.shape[1:]:
            raise MetricDefinitionError("mask must be [H,N]")
        out = np.full((S.shape[0], S.shape[2]), np.nan)
        for m in range(S.shape[0]):
            for n in range(S.shape[2]):
                v = S[m, M[:, n], n]
                if v.size > ddof:
                    out[m, n] = np.var(v, ddof=ddof)
        return out
    if S.shape[1] <= ddof:
        raise MetricDefinitionError("horizon must exceed ddof")
    return np.var(S, axis=1, ddof=ddof)


def temporal_variance_contract(
    simulated: np.ndarray,
    observed: np.ndarray,
    *,
    recording: str,
    origin: int,
    mask: np.ndarray | None = None,
    ddof: int = 1,
) -> dict:
    """One matched window under the final contract.

    Returns the simulated mean within-trajectory variance, the observed
    within-window variance, and their ratio.  Zero/near-zero denominators are
    returned as ``None``/undefined rather than silently regularised.
    """
    S = _as_samples(simulated)
    y = np.asarray(observed, float)
    if S.ndim != 3 or y.ndim != 2 or S.shape[1:] != y.shape:
        raise MetricDefinitionError("simulated [M,H,N] and observed [H,N] required")
    vs = within_trajectory_variance(S, mask=mask, ddof=ddof)
    if mask is None:
        vo = np.var(y, axis=0, ddof=ddof)
    else:
        M = np.asarray(mask, bool)
        vo = np.array([np.var(y[M[:, n], n], ddof=ddof) if M[:, n].sum() > ddof else np.nan for n in range(y.shape[1])])
    sim = float(np.nanmean(vs))
    obs = float(np.nanmean(vo))
    ratio = float(sim / obs) if np.isfinite(obs) and obs > 1e-12 else None
    return {
        "recording": recording,
        "origin": int(origin),
        "horizon": int(y.shape[0]),
        "neurons": int(y.shape[1]),
        "n_members": int(S.shape[0]),
        "n_time": int(y.shape[0]),
        "ddof": int(ddof),
        "estimand": "within_trajectory_temporal_variance",
        "simulated_temporal": sim,
        "observed_temporal": obs,
        "ratio": ratio,
        "simulated_per_neuron": vs.mean(axis=0).tolist(),
        "observed_per_neuron": np.asarray(vo).tolist(),
        "undefined_ratio": ratio is None,
    }


def aggregate_temporal_contract(windows: Iterable[dict]) -> dict:
    """A-E aggregation for matched windows with explicit estimands."""
    ws = [w for w in windows if w.get("ratio") is not None]
    if not ws:
        raise MetricDefinitionError("no estimable windows")
    ratios = np.array([w["ratio"] for w in ws], float)
    by_rec: dict[str, list[float]] = {}
    for w in ws:
        by_rec.setdefault(w["recording"], []).append(w["ratio"])
    rec_means = np.array([np.mean(v) for v in by_rec.values()])
    sim = np.array([w["simulated_temporal"] for w in ws])
    obs = np.array([w["observed_temporal"] for w in ws])
    return {
        "A_equal_recording_mean_of_ratios": float(rec_means.mean()),
        "B_ratio_of_aggregated_variances": float(sim.mean() / obs.mean()) if obs.mean() > 0 else None,
        "C_median_recording_ratio": float(np.median(rec_means)),
        "D_per_recording_mean_ratios": {k: float(np.mean(v)) for k, v in sorted(by_rec.items())},
        "E_window_ratio_quantiles": {
            "n": int(ratios.size), "q05": float(np.quantile(ratios, .05)),
            "q25": float(np.quantile(ratios, .25)), "median": float(np.median(ratios)),
            "q75": float(np.quantile(ratios, .75)), "q95": float(np.quantile(ratios, .95)),
        },
        "n_windows": int(len(ws)),
        "n_recordings": int(len(by_rec)),
        "undefined_windows": int(len(list(windows)) - len(ws)),
        "note": "A weights recordings equally; B weights windows/neurons by their variance. Both are reported.",
    }

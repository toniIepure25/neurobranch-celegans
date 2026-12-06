"""Named variance estimands and guarded comparisons.

A variance number is not comparable to another variance number merely because
both have units of fluorescence squared.  Every estimate carries the estimand,
conditioning set, horizon, aggregation, unit and population.  ``compare`` returns
``supported=False`` unless those fields match.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .covariance import CovarianceError, stationary_covariance

MATCH_FIELDS = ("estimand", "conditioning", "horizon", "aggregation", "unit", "population", "units")


@dataclass(frozen=True)
class VarianceEstimate:
    name: str
    value: float
    estimand: str
    conditioning: str
    horizon: int | str | None
    aggregation: str
    unit: str
    population: str
    units: str
    n: int
    supported: bool = True
    reason: str = ""
    by_horizon: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["by_horizon"] = list(self.by_horizon) if self.by_horizon is not None else None
        return out


def unsupported(
    name: str,
    reason: str,
    *,
    estimand: str,
    conditioning: str,
    horizon: int | str | None,
    aggregation: str,
    unit: str,
    population: str,
    units: str,
    n: int = 0,
) -> VarianceEstimate:
    return VarianceEstimate(
        name=name,
        value=float("nan"),
        estimand=estimand,
        conditioning=conditioning,
        horizon=horizon,
        aggregation=aggregation,
        unit=unit,
        population=population,
        units=units,
        n=n,
        supported=False,
        reason=reason,
    )


def ensemble_predictive_variance(samples, *, horizon: int | None = None) -> VarianceEstimate:
    """Variance across independent replicate forecasts from a common history.

    ``samples`` is ``[n_replicates, H, m]``.  This is the only estimator here
    that targets *predictive* ensemble variance at a horizon.
    """
    S = np.asarray(samples, float)
    if S.ndim != 3 or S.shape[0] < 2:
        raise ValueError("samples must be [n_replicates>=2, H, m]")
    n, H, m = S.shape
    per_h = S.var(axis=0, ddof=1)  # [H,m]
    by_h = per_h.mean(axis=1)
    if horizon is None:
        value = float(by_h.mean())
        hfield: int | str = "1..H"
        reason = ""
    else:
        if not 1 <= horizon <= H:
            raise ValueError("horizon out of range")
        value = float(by_h[horizon - 1])
        hfield = int(horizon)
        reason = ""
    return VarianceEstimate(
        name="ensemble_predictive_variance",
        value=value,
        estimand="ensemble_predictive_variance_common_history",
        conditioning="common initial history; independent replicate trajectories",
        horizon=hfield,
        aggregation="mean over observed units and supplied horizons" if horizon is None else "mean over observed units",
        unit="observation",
        population="replicate ensemble at the stated horizon",
        units="observation_units_squared",
        n=n,
        reason=reason,
        by_horizon=tuple(float(x) for x in by_h),
        metadata={"n_replicates": n, "n_horizons": H, "n_units": m},
    )


def within_trajectory_temporal_variance(samples, *, horizon: int | None = None) -> VarianceEstimate:
    """Time variance inside each simulated trajectory, then averaged.

    ``samples`` is ``[n_trajectories, H, m]``.  This is *not* ensemble variance.
    """
    S = np.asarray(samples, float)
    if S.ndim != 3 or S.shape[0] < 2 or S.shape[1] < 2:
        raise ValueError("samples must be [n_trajectories>=2, H>=2, m]")
    n, H, m = S.shape
    if horizon is not None:
        if not 1 <= horizon <= H:
            raise ValueError("horizon out of range")
        # A single horizon has no temporal variance; refuse the substitution.
        return unsupported(
            "within_trajectory_temporal_variance",
            "a single horizon does not define within-trajectory temporal variance",
            estimand="within_trajectory_temporal_variance",
            conditioning="inside one trajectory",
            horizon=horizon,
            aggregation="mean over trajectories and units",
            unit="observation",
            population="simulated trajectories",
            units="observation_units_squared",
            n=n,
        )
    per_traj = S.var(axis=1, ddof=1)  # [n,m]
    value = float(per_traj.mean())
    return VarianceEstimate(
        name="within_trajectory_temporal_variance",
        value=value,
        estimand="within_trajectory_temporal_variance",
        conditioning="inside one trajectory over the declared window",
        horizon="1..H",
        aggregation="mean over trajectories and units",
        unit="observation",
        population="simulated trajectories",
        units="observation_units_squared",
        n=n,
        by_horizon=None,
        metadata={"n_trajectories": n, "n_horizons": H, "n_units": m},
    )


def across_origin_variance(predictions, *, horizon: int | None = None) -> VarianceEstimate:
    """Variance across forecast origins at a fixed horizon.

    ``predictions`` is ``[n_origins, H, m]``.  Origins may be dependent; report
    their grouping and use a block bootstrap if inference is required.
    """
    S = np.asarray(predictions, float)
    if S.ndim != 3 or S.shape[0] < 2:
        raise ValueError("predictions must be [n_origins>=2, H, m]")
    n, H, m = S.shape
    per_h = S.var(axis=0, ddof=1)
    by_h = per_h.mean(axis=1)
    if horizon is None:
        value = float(by_h.mean())
        hfield: int | str = "1..H"
    else:
        if not 1 <= horizon <= H:
            raise ValueError("horizon out of range")
        value = float(by_h[horizon - 1])
        hfield = int(horizon)
    return VarianceEstimate(
        name="across_origin_variance",
        value=value,
        estimand="across_origin_variance",
        conditioning="fixed horizon; origins sampled from the declared population",
        horizon=hfield,
        aggregation="mean over observed units and supplied horizons" if horizon is None else "mean over observed units",
        unit="forecast origin",
        population="forecast origins",
        units="observation_units_squared",
        n=n,
        by_horizon=tuple(float(x) for x in by_h),
        metadata={"n_origins": n, "n_horizons": H, "n_units": m, "dependence": "origins may overlap"},
    )


def across_recording_variance(recording_values) -> VarianceEstimate:
    """Variance of one recording-level statistic across recordings."""
    x = np.asarray(recording_values, float).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return unsupported(
            "across_recording_variance",
            "fewer than two recording-level values",
            estimand="across_recording_variance",
            conditioning="one value per recording",
            horizon=None,
            aggregation="variance across recordings",
            unit="recording",
            population="recordings",
            units="statistic_units_squared",
            n=int(x.size),
        )
    return VarianceEstimate(
        name="across_recording_variance",
        value=float(np.var(x, ddof=1)),
        estimand="across_recording_variance",
        conditioning="one value per recording",
        horizon=None,
        aggregation="variance across recordings",
        unit="recording",
        population="recordings",
        units="statistic_units_squared",
        n=int(x.size),
        metadata={"mean": float(x.mean()), "values": [float(v) for v in x]},
    )


def stationary_process_variance(
    A,
    Q,
    *,
    C=None,
    R=None,
) -> VarianceEstimate:
    """Stationary observation variance implied by ``P=A P A^T+Q``.

    Returns an unsupported estimate when the stationary law does not exist
    (spectral radius >= 1) or the observation model is invalid.
    """
    A = np.asarray(A, float)
    Q = np.asarray(Q, float)
    try:
        P = stationary_covariance(A, Q)
        n = A.shape[0]
        if C is None:
            Cm = np.eye(n)
        else:
            Cm = np.asarray(C, float)
            if Cm.shape[1] != n:
                raise CovarianceError("C shape incompatible")
        if R is None:
            Rm = np.zeros((Cm.shape[0], Cm.shape[0]))
        else:
            Rm = np.asarray(R, float)
            if Rm.shape != (Cm.shape[0], Cm.shape[0]):
                raise CovarianceError("R shape incompatible")
        S = Cm @ P @ Cm.T + Rm
        diag = np.diag(S)
        if np.any(diag < -1e-10):
            raise CovarianceError("negative stationary observation variance")
    except (CovarianceError, ValueError, np.linalg.LinAlgError) as exc:
        return unsupported(
            "stationary_process_variance",
            str(exc),
            estimand="stationary_process_variance",
            conditioning="stationary law; infinite horizon",
            horizon="infinite",
            aggregation="mean over observed units",
            unit="observation",
            population="stationary process",
            units="observation_units_squared",
        )
    return VarianceEstimate(
        name="stationary_process_variance",
        value=float(np.mean(np.clip(diag, 0.0, None))),
        estimand="stationary_process_variance",
        conditioning="stationary law; infinite horizon",
        horizon="infinite",
        aggregation="mean over observed units",
        unit="observation",
        population="stationary process",
        units="observation_units_squared",
        n=1,
        metadata={"state_covariance_trace": float(np.trace(P)), "observation_covariance": S.tolist()},
    )


def lagged_covariance(series, lag: int = 1) -> VarianceEstimate:
    """Average lag-``lag`` autocovariance, with the sign convention Cov(x_t,x_{t-lag})."""
    X = np.asarray(series, float)
    if X.ndim == 2:
        X = X[None, :, :]
    if X.ndim != 3:
        raise ValueError("series must be [time, m] or [n_series, time, m]")
    if lag < 0 or lag >= X.shape[1]:
        raise ValueError("lag out of range")
    vals = []
    for traj in X:
        if lag == 0:
            vals.append(np.var(traj, axis=0, ddof=1))
        else:
            a = traj[:-lag]
            b = traj[lag:]
            a = a - a.mean(axis=0, keepdims=True)
            b = b - b.mean(axis=0, keepdims=True)
            vals.append(np.mean(a * b, axis=0))
    vals = np.asarray(vals)
    if lag == 0:
        value = float(np.mean(vals))
        kind = "variance"
    else:
        value = float(np.mean(vals))
        kind = "covariance"
    return VarianceEstimate(
        name=f"lagged_{kind}",
        value=value,
        estimand=f"lagged_{kind}",
        conditioning="within trajectory over the declared window",
        horizon="1..H",
        aggregation="mean over trajectories and units",
        unit="observation",
        population="simulated or observed trajectories",
        units="observation_units_squared",
        n=int(X.shape[0]),
        metadata={"lag": int(lag), "by_unit": np.mean(vals, axis=0).tolist()},
    )


def compare_variance_estimates(a: VarianceEstimate, b: VarianceEstimate) -> dict[str, Any]:
    """Return a ratio only if the estimand contracts match exactly."""
    mismatches = {
        field: {"left": getattr(a, field), "right": getattr(b, field)}
        for field in MATCH_FIELDS
        if getattr(a, field) != getattr(b, field)
    }
    if not a.supported or not b.supported:
        mismatches["support"] = {"left": a.supported, "right": b.supported}
    comparable = not mismatches
    if not comparable:
        return {
            "comparable": False,
            "ratio": None,
            "reason": "estimand contract mismatch; no ratio is defined",
            "mismatches": mismatches,
        }
    if a.value <= 0 or b.value <= 0:
        return {
            "comparable": False,
            "ratio": None,
            "reason": "non-positive variance; ratio undefined",
            "mismatches": {"value": {"left": a.value, "right": b.value}},
        }
    return {
        "comparable": True,
        "ratio": float(a.value / b.value),
        "reason": "matched estimand contract",
        "mismatches": {},
    }


def check_common_units(a: VarianceEstimate, b: VarianceEstimate) -> bool:
    return a.units == b.units and a.unit == b.unit

"""Minimal benchmark adapter used by integration tests and future V14 entry points."""

from __future__ import annotations

import numpy as np

from .scores import MetricDefinitionError, joint_trajectory_energy, pit_summary, pit_values
from .spec import EvaluationSpec, InterfaceError, MetricRequest, validate_metric_compatibility

# Superseded metric identifiers must not silently resolve to a final metric.
SUPERSEDED_METRIC_IDS = {
    "v13.energy.8member.selfpair",
    "v13.variogram.per_horizon",
    "v12.metrics.energy_score",
    "v12.metrics.variogram_score",
}


def run_benchmark_case(
    spec: EvaluationSpec,
    metric: MetricRequest,
    samples: np.ndarray,
    observed: np.ndarray,
) -> float:
    """Actual benchmark call site for a final metric.

    This function is deliberately small: it validates the information contract
    and dispatches only to ``evaluation_final`` primitives.
    """
    if metric.metric_id in SUPERSEDED_METRIC_IDS:
        raise InterfaceError(f"superseded metric id refused: {metric.metric_id}")
    validate_metric_compatibility(spec, metric)
    S = np.asarray(samples, float)
    y = np.asarray(observed, float)
    if metric.metric_id == "joint_trajectory_energy_fair":
        if spec.prediction_mode != "conditional":
            raise InterfaceError("joint trajectory energy requires a trajectory prediction mode")
        return joint_trajectory_energy(S, y, estimator="fair")
    if metric.metric_id == "joint_trajectory_energy_empirical":
        return joint_trajectory_energy(S, y, estimator="empirical")
    if metric.metric_id == "marginal_pit_ks":
        sd = np.sqrt(np.maximum(np.diag(np.cov(S.reshape(S.shape[0], -1), rowvar=False)), 1e-300))
        u = pit_values(y.reshape(-1), S.reshape(S.shape[0], -1).mean(0), sd)
        return float(pit_summary(u)["ks_statistic"])
    raise MetricDefinitionError(f"unsupported final metric: {metric.metric_id}")

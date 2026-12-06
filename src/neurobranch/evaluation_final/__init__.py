"""Final V13-B evaluation interface.

This package is the only sanctioned entry point for V14 metric scoring.  It
deliberately does not re-export V11/V12 metric functions; historical modules
remain importable for archaeology but are not the default benchmark interface.
"""

from .scores import (
    MetricDefinitionError,
    VariogramPairs,
    aggregate_temporal_contract,
    energy_score_empirical,
    energy_score_fair,
    interval_width,
    joint_trajectory_energy,
    pit_summary,
    pit_values,
    quantile_calibration,
    randomized_pit_empirical,
    temporal_variance_contract,
    variogram_pairs,
    variogram_score,
    variogram_score_crossfit,
    variogram_score_empirical,
    within_trajectory_variance,
)
from .deterministic import (
    deterministic_panel,
    mae,
    mse,
    prediction_score,
    relative_mse,
    rmse,
)
from .inference import (
    cluster_bootstrap_ci,
    equal_recording_mean,
    exact_sign_flip_paired,
    iid_window_se,
    leave_one_recording_out,
)
from .spec import (
    SPEC_VERSION,
    EvaluationRecord,
    EvaluationSpec,
    InterfaceError,
    MetricRequest,
    validate_metric_compatibility,
)

__all__ = [
    "SPEC_VERSION",
    "deterministic_panel",
    "mae",
    "mse",
    "prediction_score",
    "relative_mse",
    "rmse",
    "cluster_bootstrap_ci",
    "equal_recording_mean",
    "exact_sign_flip_paired",
    "iid_window_se",
    "leave_one_recording_out",
    "EvaluationRecord",
    "EvaluationSpec",
    "InterfaceError",
    "MetricRequest",
    "MetricDefinitionError",
    "VariogramPairs",
    "aggregate_temporal_contract",
    "energy_score_empirical",
    "energy_score_fair",
    "interval_width",
    "joint_trajectory_energy",
    "pit_summary",
    "pit_values",
    "quantile_calibration",
    "randomized_pit_empirical",
    "temporal_variance_contract",
    "variogram_pairs",
    "variogram_score",
    "variogram_score_crossfit",
    "variogram_score_empirical",
    "within_trajectory_variance",
    "validate_metric_compatibility",
]

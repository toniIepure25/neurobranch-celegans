"""Metric-integrity repairs for predictive covariance, coverage and variance.

This package is additive.  It does not modify V11/V12 implementations or their
frozen artefacts.
"""

from .covariance import (
    CovarianceError,
    PredictiveLaw,
    predictive_law,
    process_noise_covariance,
    propagate_state_moments,
    state_cross_covariance,
    stationary_covariance,
    var_companion,
)
from .coverage import (
    GaussianRegion,
    empirical_region,
    marginal_coverage,
    marginal_interval,
    monte_carlo_summary,
    nominal_coverage_check,
    region_coverage,
    simultaneous_region,
    trajectory_region,
)
from .variance import (
    VarianceEstimate,
    across_origin_variance,
    across_recording_variance,
    compare_variance_estimates,
    ensemble_predictive_variance,
    lagged_covariance,
    stationary_process_variance,
    unsupported,
    within_trajectory_temporal_variance,
)

__all__ = [
    "CovarianceError",
    "GaussianRegion",
    "PredictiveLaw",
    "VarianceEstimate",
    "across_origin_variance",
    "across_recording_variance",
    "compare_variance_estimates",
    "empirical_region",
    "ensemble_predictive_variance",
    "lagged_covariance",
    "marginal_coverage",
    "marginal_interval",
    "monte_carlo_summary",
    "nominal_coverage_check",
    "predictive_law",
    "process_noise_covariance",
    "propagate_state_moments",
    "region_coverage",
    "simultaneous_region",
    "state_cross_covariance",
    "stationary_covariance",
    "stationary_process_variance",
    "trajectory_region",
    "unsupported",
    "var_companion",
    "within_trajectory_temporal_variance",
]
